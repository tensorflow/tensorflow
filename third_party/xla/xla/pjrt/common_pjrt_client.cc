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

#include "xla/pjrt/common_pjrt_client.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/base/casts.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/functional/any_invocable.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/vlog_is_on.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "llvm/Support/MathExtras.h"
#include "riegeli/bytes/cord_reader.h"
#include "riegeli/bytes/string_reader.h"
#include "xla/backends/cpu/alignment.h"
#include "xla/debug_options_flags.h"
#include "xla/error/error_codes.h"
#include "xla/executable_run_options.h"
#include "xla/future.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_input_output_alias_config.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/abstract_tracked_device_buffer.h"
#include "xla/pjrt/async_work_runner.h"
#include "xla/pjrt/c/pjrt_c_api_device_event.h"
#include "xla/pjrt/chunk_transfer_utils.h"
#include "xla/pjrt/device_event.h"
#include "xla/pjrt/device_event_utils.h"
#include "xla/pjrt/dynamic_pad_to_static.h"
#include "xla/pjrt/dynamic_shapes.h"
#include "xla/pjrt/host_callback.h"
#include "xla/pjrt/host_memory_spaces.h"
#include "xla/pjrt/host_to_device_transfer_manager.h"
#include "xla/pjrt/infer_dispatch_info.h"
#include "xla/pjrt/linearize_throttler.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/plugin/xla_cpu/cpu_topology.h"
#include "xla/pjrt/raw_buffer.h"
#include "xla/pjrt/raw_pjrt_client.h"
#include "xla/pjrt/staging_buffer.h"
#include "xla/pjrt/strided_gather.h"
#include "xla/pjrt/swap_raw_buffer.h"
#include "xla/pjrt/thread_pool_async_work_runner.h"
#include "xla/pjrt/tiled_linearizer.h"
#include "xla/pjrt/transpose.h"
#include "xla/pjrt/undonatable_common_pjrt_buffer.h"
#include "xla/pjrt/utils.h"
#include "xla/primitive_util.h"
#include "xla/runtime/device_id.h"
#include "xla/service/dump.h"
#include "xla/service/hlo.pb.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/concurrency/async_value.h"
#include "xla/tsl/concurrency/async_value_ref.h"
#include "xla/tsl/concurrency/ref_count.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/context.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/platform/denormal.h"
#include "tsl/platform/numa.h"
#include "tsl/profiler/lib/connected_traceme.h"
#include "tsl/profiler/lib/context_types.h"
#include "tsl/profiler/lib/scoped_memory_debug_annotation.h"
#include "tsl/profiler/lib/traceme.h"

namespace xla {
namespace {

// Wraps an AsyncWorkRunner so tasks run with denormal flushing disabled.
// tsl::thread::ThreadPool enables ScopedFlushDenormal (FTZ+DAZ), which loses
// subnormal low terms during F64 <-> EF57 conversions.
// TODO(phawkins): Add support for non-FTZ semantics to tsl::thread::ThreadPool
// and remove this wrapper.
class DontFlushDenormalAsyncWorkRunner final : public AsyncWorkRunner {
 public:
  explicit DontFlushDenormalAsyncWorkRunner(
      std::unique_ptr<AsyncWorkRunner> runner)
      : runner_(std::move(runner)) {}

  void Execute(Task task) override {
    runner_->Execute([task = std::move(task)]() mutable {
      tsl::port::ScopedDontFlushDenormal dont_flush;
      std::move(task)();
    });
  }

 private:
  std::unique_ptr<AsyncWorkRunner> runner_;
};

class CommonHostMemoryForDeviceManager : public PjRtHostMemoryForDeviceManager {
 public:
  explicit CommonHostMemoryForDeviceManager(CommonPjRtClient* client)
      : client_(client) {}

  ~CommonHostMemoryForDeviceManager() override = default;

  absl::StatusOr<PjRtChunk> ToDeviceLayout(const void* src_data,
                                           size_t src_size,
                                           const Shape& host_shape,
                                           const Shape& device_shape) override;

  absl::Status ToHostLayout(const void* src_data, size_t src_size,
                            const Shape& src_shape, void* dst_data,
                            size_t dst_size, const Shape& dst_shape) override;

 private:
  CommonPjRtClient* client_ = nullptr;
};

absl::StatusOr<PjRtChunk> CommonHostMemoryForDeviceManager::ToDeviceLayout(
    const void* src_data, size_t src_size, const Shape& host_shape,
    const Shape& device_shape) {
  absl::InlinedVector<int64_t, 4> strides(host_shape.dimensions().size());

  ABSL_RETURN_IF_ERROR(ShapeUtil::ByteStrides(host_shape, absl::MakeSpan(strides)));

  ABSL_ASSIGN_OR_RETURN(size_t staging_size, client_->GetDmaByteCount(device_shape));
  tsl::AsyncValueRef<PjRtStagingBuffer> staging_buffer;
  if (client_->linearize_throttler() != nullptr) {
    ABSL_ASSIGN_OR_RETURN(staging_buffer,
                     client_->linearize_throttler()
                         ->AllocateStagingDest(
                             /*sync=*/true, staging_size, /*reused_buffer=*/{})
                         .Allocate());
  } else {
    auto vec = std::make_unique<std::vector<uint8_t>>(staging_size);
    absl::Span<uint8_t> span = absl::MakeSpan(*vec);
    staging_buffer =
        PjRtStagingBuffer::Create(span, [vec = std::move(vec)]() {});
  }
  absl::Span<uint8_t> linearized_data = staging_buffer->data();

  ABSL_RETURN_IF_ERROR(client_->Linearize(linearized_data, src_data, strides,
                                     device_shape, /*dynamic_sizes=*/{},
                                     /*memory_space=*/nullptr));

  return PjRtChunk(linearized_data.data(), linearized_data.size(),
                   [staging_buffer = staging_buffer.ReleaseRCRef()](
                       void*) mutable { staging_buffer.reset(); });
}

absl::Status CommonHostMemoryForDeviceManager::ToHostLayout(
    const void* src_data, size_t src_size, const Shape& src_shape,
    void* dst_data, size_t dst_size, const Shape& dst_shape) {
  const auto& device_shape = src_shape;

  MutableBorrowingLiteral borrowing_literal(static_cast<char*>(dst_data),
                                            dst_shape);

  auto delinearize = [&] {
    return client_->Delinearize(
        absl::MakeConstSpan(static_cast<const uint8_t*>(src_data), src_size),
        device_shape, &borrowing_literal, /*memory_space=*/nullptr);
  };
  if (client_->linearize_throttler() != nullptr) {
    // Hold delinearization capacity while delinearizing, which throttles
    // asynchronous delinearizations.
    size_t delinearize_size =
        PjRtShapeAndMetadataTransferRequirements::Get(device_shape).size;
    return client_->linearize_throttler()->ThrottleSyncDelinearize(
        delinearize_size, delinearize);
  }
  return delinearize();
}

int64_t DeviceChunkOffsetBytes(const TransposePlan& plan, bool is_h2d,
                               int chunk_id) {
  return is_h2d ? plan.OutputChunkOffsetBytes(chunk_id)
                : plan.InputChunkOffsetBytes(chunk_id);
}

int64_t DeviceChunkSizeBytes(const TransposePlan& plan, bool is_h2d,
                             int chunk_id) {
  return is_h2d ? plan.OutputChunkSizeBytes(chunk_id)
                : plan.InputChunkSizeBytes(chunk_id);
}

// Writes the zero-padded dynamic-shape metadata prefix (`dynamic_sizes` as
// little-endian uint32s followed by zero bytes up to `prefix_bytes`) to `dst`.
void WriteMetadataPrefix(uint8_t* dst, size_t prefix_bytes,
                         absl::Span<const uint32_t> dynamic_sizes) {
  CHECK_GE(prefix_bytes, dynamic_sizes.size() * sizeof(uint32_t));
  std::memset(dst, 0, prefix_bytes);
  std::memcpy(dst, dynamic_sizes.data(),
              dynamic_sizes.size() * sizeof(uint32_t));
}

// TPU stores bounded dynamic tensors packed to their runtime `dynamic_sizes`
// rather than their static bounds (e.g., `f64[<=8, 129, 257]` with
// `dynamic_sizes = {6, 129, 257}` is laid out on device as `f64[6, 129, 257]`,
// placing its second 32-bit plane right after the 6-slice first plane, and
// shrinking a 2nd-minor dim below 8 changes its compact tile). When
// `dynamic_sizes` is smaller than `device_shape.dimensions()`, returns that
// static runtime shape with updated tiling via `UpdateLayoutForDynamicShapes`
// (preserving `dynamic_shape_metadata_prefix_bytes` across
// `clear_dynamic_dimensions()`); otherwise returns `std::nullopt`.
absl::StatusOr<std::optional<Shape>> ResolveRuntimeDeviceShape(
    const CommonPjRtClient& client, const Shape& device_shape,
    absl::Span<const uint32_t> dynamic_sizes, PjRtMemorySpace* memory_space) {
  if (dynamic_sizes.empty() ||
      absl::c_equal(dynamic_sizes, device_shape.dimensions())) {
    return std::nullopt;
  }
  const int64_t prefix_bytes =
      device_shape.has_layout()
          ? device_shape.layout().dynamic_shape_metadata_prefix_bytes()
          : 0;
  Shape runtime_shape = device_shape;
  for (int i = 0; i < dynamic_sizes.size(); ++i) {
    runtime_shape.set_dimensions(i, dynamic_sizes[i]);
  }
  runtime_shape.clear_dynamic_dimensions();
  ABSL_ASSIGN_OR_RETURN(runtime_shape,
                   client.UpdateLayoutForDynamicShapes(
                       memory_space != nullptr ? memory_space->kind_id() : 0,
                       std::move(runtime_shape)));
  if (prefix_bytes > 0 && runtime_shape.has_layout()) {
    runtime_shape.mutable_layout()->set_dynamic_shape_metadata_prefix_bytes(
        prefix_bytes);
  }
  return runtime_shape;
}

// Pipelines multi-chunk host<->staging transposes and staging<->device DMAs
// across at most `kMaxStages` staging buffer slots:
//   - H2D: Stage 1 transposes `host_ptr_ -> slot`; Stage 2 DMAs `slot ->
//     raw_buffer_`.
//   - D2H: Stage 1 DMAs `raw_buffer_ -> slot`; Stage 2 transposes `slot ->
//     host_ptr_`.
//
// For host-resident `SwapRawBuffer`s, `staging_buf_` is empty (`slot ==
// nullptr`) and each chunk executes directly in-place against the swap slab
// (falling back to a per-chunk scratch buffer only when a chunk straddles a
// slab boundary).
class PipelinedChunkedTransfer {
 public:
  static constexpr int kMaxStages = 4;
  using HostPtr = std::variant<const void*, void*>;

  PipelinedChunkedTransfer(
      AsyncWorkRunner* runner, std::shared_ptr<TransposePlan> plan,
      HostPtr host_ptr, int total_chunks, int num_stages, size_t slot_bytes,
      int64_t prefix_bytes, size_t tail_pad_bytes,
      absl::InlinedVector<uint32_t, 4> dynamic_sizes, uint64_t context_id,
      tsl::AsyncValueRef<PjRtStagingBuffer> staging_buf,
      PjRtRawBufferRef raw_buffer, PjRtDeviceEventPromiseRef dma_promise,
      absl::AnyInvocable<void(const absl::Status&) &&> on_host_done)
      : runner_(runner),
        plan_(std::move(plan)),
        host_ptr_(host_ptr),
        total_chunks_(total_chunks),
        is_h2d_(std::holds_alternative<const void*>(host_ptr_)),
        slot_bytes_(slot_bytes),
        num_planes_(plan_->NumChunkPlanes()),
        plane_stride_(plan_->ChunkPlaneStrideBytes()),
        prefix_bytes_(prefix_bytes),
        tail_pad_bytes_(tail_pad_bytes),
        dynamic_sizes_(std::move(dynamic_sizes)),
        context_id_(context_id),
        context_(tsl::ContextKind::kThread),
        staging_buf_(std::move(staging_buf)),
        raw_buffer_(std::move(raw_buffer)),
        dma_promise_(std::move(dma_promise)),
        on_host_done_(std::move(on_host_done)),
        next_chunk_(num_stages - 1),
        in_flight_stages_(num_stages) {
    DCHECK_GE(prefix_bytes_, 0);
    DCHECK(is_h2d_ || prefix_bytes_ == 0);
  }

  void Start(std::shared_ptr<PipelinedChunkedTransfer> self, int num_stages) {
    if (const absl::Status* error = staging_buf_.GetErrorIfPresent()) {
      return Finish(*error);
    }
    uint8_t* base_ptr = staging_buf_->data().data();
    const bool exact_slots = total_chunks_ <= kMaxStages;
    for (int s = 0; s < num_stages; ++s) {
      uint8_t* slot = nullptr;
      if (base_ptr != nullptr) {
        slot = base_ptr + (s > 0 ? prefix_bytes_ : 0) +
               (exact_slots
                    ? num_planes_ * DeviceChunkOffsetBytes(*plan_, is_h2d_, s)
                    : s * slot_bytes_);
      }
      // Run the last chunk on the final slot, which holds `tail_pad_bytes_`.
      IssueChunk(self, s == num_stages - 1 ? total_chunks_ - 1 : s, slot);
    }
  }

 private:
  // Once all chunks complete Stage 1 (host->staging transpose for H2D, or
  // device->staging DMA for D2H), release the Stage 1 source (`host_ptr_` for
  // H2D, `raw_buffer_` for D2H) while Stage 2 drains `staging_buf_`.
  void CompleteStage1Chunk() {
    absl::AnyInvocable<void(const absl::Status&) &&> host_done;
    PjRtRawBufferRef raw_to_release;
    PjRtDeviceEventPromiseRef promise;
    {
      absl::MutexLock lock(mu_);
      if (++stage1_done_chunks_ < total_chunks_ || !status_.ok()) {
        return;
      }
      if (is_h2d_) {
        host_done = std::move(on_host_done_);
      } else {
        raw_to_release = std::move(raw_buffer_);
        promise = std::move(dma_promise_);
      }
    }
    raw_to_release.reset();
    if (host_done) {
      std::move(host_done)(absl::OkStatus());
    }
    if (promise) {
      promise.SetReady();
    }
  }

  // Takes `final_status` by value because releasing `staging_buf_` below may
  // destroy the `ErrorAsyncValue` owning the caller's status (see `Start`).
  void Finish(absl::Status final_status) {
    tsl::AsyncValueRef<PjRtStagingBuffer> staging_to_release;
    PjRtRawBufferRef raw_to_release;
    absl::AnyInvocable<void(const absl::Status&) &&> host_done;
    PjRtDeviceEventPromiseRef promise;
    {
      absl::MutexLock lock(mu_);
      staging_to_release = std::move(staging_buf_);
      raw_to_release = std::move(raw_buffer_);
      host_done = std::move(on_host_done_);
      promise = std::move(dma_promise_);
    }
    staging_to_release.reset();
    raw_to_release.reset();
    if (host_done) {
      std::move(host_done)(final_status);
    }
    if (promise) {
      final_status.ok() ? promise.SetReady()
                        : promise.SetError(std::move(final_status));
    }
  }

  // Advances `slot` to the next chunk after Stage 2 completes, or finishes the
  // transfer once all in-flight slots drain.
  void CompleteStage2Chunk(std::shared_ptr<PipelinedChunkedTransfer> self,
                           uint8_t* slot, const absl::Status& chunk_status) {
    int next = -1;
    absl::Status final_status;
    {
      absl::MutexLock lock(mu_);
      status_.Update(chunk_status);
      if (status_.ok() && next_chunk_ < total_chunks_ - 1) {
        next = next_chunk_++;
      } else if (--in_flight_stages_ > 0) {
        return;
      } else {
        final_status = status_;
      }
    }
    if (next >= 0) {
      return IssueChunk(std::move(self), next, slot);
    }
    Finish(std::move(final_status));
  }

  void IssueChunk(std::shared_ptr<PipelinedChunkedTransfer> self, int chunk_id,
                  uint8_t* slot) {
    runner_->Execute([this, self = std::move(self), chunk_id, slot]() mutable {
      tsl::WithContext wc(context_);
      const size_t bytes = DeviceChunkSizeBytes(*plan_, is_h2d_, chunk_id);
      tsl::profiler::TraceMeConsumer traceme(
          [&] {
            return tsl::profiler::TraceMeEncode(
                is_h2d_ ? "PipelinedChunkedTransfer::H2DChunk"
                        : "PipelinedChunkedTransfer::D2HIssueChunk",
                {{"chunk_id", chunk_id}, {"bytes", num_planes_ * bytes}});
          },
          tsl::profiler::ContextType::kPjRt, context_id_);
      CHECK_LE(num_planes_ * bytes, slot_bytes_);
      const size_t per_plane_offset =
          DeviceChunkOffsetBytes(*plan_, is_h2d_, chunk_id);
      const size_t chunk_prefix = chunk_id == 0 ? prefix_bytes_ : 0;
      const size_t chunk_tail_pad =
          chunk_id == total_chunks_ - 1 ? tail_pad_bytes_ : 0;
      auto plane_offset = [&](int p) -> size_t {
        return prefix_bytes_ + p * plane_stride_ + per_plane_offset;
      };
      if (auto* const swap = raw_buffer_->down_cast<SwapRawBuffer>();
          swap != nullptr) {
        if (chunk_prefix > 0) {
          const size_t sizes_bytes = dynamic_sizes_.size() * sizeof(uint32_t);
          absl::Status status =
              swap->CopyFromHostSync(dynamic_sizes_.data(), 0, sizes_bytes);
          if (status.ok()) {
            status = swap->ZeroSync(sizes_bytes, chunk_prefix - sizes_bytes);
          }
          if (!status.ok()) {
            return CompleteStage2Chunk(std::move(self), slot, status);
          }
        }
        for (int p = 0; p < num_planes_; ++p) {
          if (absl::Status status = swap->ValidateSlice(plane_offset(p), bytes);
              !status.ok()) {
            return CompleteStage2Chunk(std::move(self), slot, status);
          }
        }
        std::unique_ptr<uint8_t[]> scratch;
        std::optional<absl::Span<uint8_t>> direct =
            num_planes_ == 1 ? swap->GetContiguousSpan(plane_offset(0), bytes)
                             : std::nullopt;
        uint8_t* device_ptr = nullptr;
        if (direct.has_value()) {
          device_ptr = direct->data();
        } else {
          scratch =
              std::make_unique_for_overwrite<uint8_t[]>(num_planes_ * bytes);
          device_ptr = scratch.get();
          if (!is_h2d_) {
            for (int p = 0; p < num_planes_; ++p) {
              if (absl::Status status = swap->CopyToHostSync(
                      device_ptr + p * bytes, plane_offset(p), bytes);
                  !status.ok()) {
                return CompleteStage2Chunk(std::move(self), slot, status);
              }
            }
          }
        }
        if (is_h2d_) {
          plan_->ExecuteChunk(chunk_id, std::get<const void*>(host_ptr_),
                              device_ptr, /*input_is_global=*/true,
                              /*output_is_global=*/false);
          if (!direct.has_value()) {
            for (int p = 0; p < num_planes_; ++p) {
              if (absl::Status status = swap->CopyFromHostSync(
                      device_ptr + p * bytes, plane_offset(p), bytes);
                  !status.ok()) {
                return CompleteStage2Chunk(std::move(self), slot, status);
              }
            }
          }
          if (chunk_tail_pad > 0) {
            if (absl::Status status = swap->ZeroSync(
                    plane_offset(num_planes_ - 1) + bytes, chunk_tail_pad);
                !status.ok()) {
              return CompleteStage2Chunk(std::move(self), slot, status);
            }
          }
        } else {
          plan_->ExecuteChunk(chunk_id, device_ptr, std::get<void*>(host_ptr_),
                              /*input_is_global=*/false,
                              /*output_is_global=*/true);
        }
        CompleteStage1Chunk();
        return CompleteStage2Chunk(std::move(self), slot, absl::OkStatus());
      }
      if (is_h2d_) {
        if (chunk_prefix > 0) {
          WriteMetadataPrefix(slot, chunk_prefix, dynamic_sizes_);
        }
        plan_->ExecuteChunk(chunk_id, std::get<const void*>(host_ptr_),
                            slot + chunk_prefix, /*input_is_global=*/true,
                            /*output_is_global=*/false);
        if (chunk_tail_pad > 0) {
          std::memset(slot + chunk_prefix + num_planes_ * bytes, 0,
                      chunk_tail_pad);
        }
      }
      // TODO(phawkins): Issue a single strided DMA across planes once
      // PjRtRawBuffer supports strided transfers.
      absl::InlinedVector<PjRtDeviceEventRef, 4> dma_events;
      absl::InlinedVector<PjRtDeviceEventPtr, 4> event_ptrs;
      absl::Status submit_status;
      for (int p = 0; p < num_planes_; ++p) {
        const size_t p_prefix = p == 0 ? chunk_prefix : 0;
        const size_t p_tail = p == num_planes_ - 1 ? chunk_tail_pad : 0;
        uint8_t* ptr = slot + chunk_prefix - p_prefix + p * bytes;
        const size_t offset = plane_offset(p) - p_prefix;
        const size_t dma_bytes = bytes + p_prefix + p_tail;
        absl::StatusOr<PjRtDeviceEventRef> ev =
            is_h2d_ ? raw_buffer_->CopyRawHostToDeviceAndReturnEvent(
                          ptr, offset, dma_bytes)
                    : raw_buffer_->CopyRawDeviceToHostAndReturnEvent(
                          ptr, offset, dma_bytes);
        if (!ev.ok()) {
          submit_status = ev.status();
          break;
        }
        event_ptrs.push_back(ev->ptr());
        dma_events.push_back(*std::move(ev));
      }
      if (is_h2d_ && submit_status.ok()) {
        CompleteStage1Chunk();
      }
      ScopedLauncher launcher([this, self = std::move(self), chunk_id, slot,
                               bytes, submit_status = std::move(submit_status),
                               dma_events = std::move(dma_events)]() mutable {
        absl::Status status = std::move(submit_status);
        status.Update(GetErrors(dma_events));
        if (!status.ok()) {
          return CompleteStage2Chunk(std::move(self), slot, status);
        }
        if (is_h2d_) {
          return CompleteStage2Chunk(std::move(self), slot, absl::OkStatus());
        }
        CompleteStage1Chunk();
        runner_->Execute([this, self = std::move(self), chunk_id, slot,
                          bytes]() mutable {
          tsl::WithContext wc(context_);
          tsl::profiler::TraceMeConsumer traceme(
              [&] {
                return tsl::profiler::TraceMeEncode(
                    "PipelinedChunkedTransfer::D2HTransposeChunk",
                    {{"chunk_id", chunk_id}, {"bytes", num_planes_ * bytes}});
              },
              tsl::profiler::ContextType::kPjRt, context_id_);
          plan_->ExecuteChunk(chunk_id, slot, std::get<void*>(host_ptr_),
                              /*input_is_global=*/false,
                              /*output_is_global=*/true);
          CompleteStage2Chunk(std::move(self), slot, absl::OkStatus());
        });
      });
      for (PjRtDeviceEventPtr ptr : event_ptrs) {
        launcher.AddDependency(ptr);
      }
    });
  }

  AsyncWorkRunner* const runner_;
  const std::shared_ptr<TransposePlan> plan_;
  const HostPtr host_ptr_;
  const int total_chunks_;
  const bool is_h2d_;
  const size_t slot_bytes_;
  const int num_planes_;
  const int64_t plane_stride_;
  const int64_t prefix_bytes_;
  const size_t tail_pad_bytes_;
  const absl::InlinedVector<uint32_t, 4> dynamic_sizes_;
  const uint64_t context_id_;
  const tsl::Context context_;

  absl::Mutex mu_;
  // Read without `mu_` in `Start` before any chunk is issued; moved out under
  // `mu_` in `Finish` only after all in-flight chunks drain.
  tsl::AsyncValueRef<PjRtStagingBuffer> staging_buf_;
  // Read without `mu_` in `IssueChunk` before Stage 1 completes; moved out
  // under `mu_` only after all chunks finish Stage 1 (`CompleteStage1Chunk` on
  // D2H) or all in-flight chunks drain (`Finish`).
  PjRtRawBufferRef raw_buffer_;
  PjRtDeviceEventPromiseRef dma_promise_ ABSL_GUARDED_BY(mu_);
  absl::AnyInvocable<void(const absl::Status&) &&> on_host_done_
      ABSL_GUARDED_BY(mu_);
  int next_chunk_ ABSL_GUARDED_BY(mu_);
  int in_flight_stages_ ABSL_GUARDED_BY(mu_);
  int stage1_done_chunks_ ABSL_GUARDED_BY(mu_) = 0;
  absl::Status status_ ABSL_GUARDED_BY(mu_);
};

void RunPipelinedChunkedTransfer(
    CommonPjRtClient* client, std::shared_ptr<TransposePlan> plan,
    const Shape& device_shape, PjRtRawBufferRef raw_buffer,
    PipelinedChunkedTransfer::HostPtr host_ptr, bool sync, uint64_t context_id,
    PjRtDeviceEventPromiseRef dma_promise,
    absl::AnyInvocable<void(const absl::Status&) &&> on_host_done,
    absl::Span<const uint32_t> dynamic_sizes = {}) {
  const bool is_h2d = std::holds_alternative<const void*>(host_ptr);
  const int total_chunks = plan->Parallelism();
  const int num_stages =
      std::min(total_chunks, PipelinedChunkedTransfer::kMaxStages);
  const int num_planes = plan->NumChunkPlanes();
  const size_t slot_bytes =
      num_planes * (is_h2d ? plan->MaxOutputChunkSizeBytes()
                           : plan->MaxInputChunkSizeBytes());
  const size_t total_device_bytes = ShapeUtil::ArraySize(device_shape);
  const int64_t prefix_bytes =
      (is_h2d && !dynamic_sizes.empty())
          ? device_shape.layout().dynamic_shape_metadata_prefix_bytes()
          : 0;
  const int last_chunk = total_chunks - 1;
  const size_t tiled_bytes =
      num_planes * (DeviceChunkOffsetBytes(*plan, is_h2d, last_chunk) +
                    DeviceChunkSizeBytes(*plan, is_h2d, last_chunk));
  CHECK_GE(total_device_bytes, tiled_bytes);
  const size_t tail_pad_bytes = total_device_bytes - tiled_bytes;
  // Record total linearized/delinearized bytes up front when the chunked
  // transfer is scheduled.
  client->raw_client()->RecordLinearizeBytes(
      is_h2d, prefix_bytes + tiled_bytes + tail_pad_bytes);

  LinearizeThrottler::StagingReservation staging;
  if (raw_buffer->down_cast<SwapRawBuffer>() != nullptr) {
    staging = LinearizeThrottler::StagingReservation(
        PjRtStagingBuffer::Create(absl::Span<uint8_t>(), []() {}));
  } else {
    const size_t staging_bytes =
        prefix_bytes +
        (total_chunks <= PipelinedChunkedTransfer::kMaxStages
             ? tiled_bytes
             : num_stages * slot_bytes) +
        tail_pad_bytes;
    if (is_h2d) {
      absl::StatusOr<LinearizeThrottler::StagingReservation> reservation =
          client->AllocateLinearizeDest(sync, staging_bytes, raw_buffer);
      staging = reservation.ok()
                    ? *std::move(reservation)
                    : LinearizeThrottler::StagingReservation(
                          tsl::MakeErrorAsyncValueRef(reservation.status()));
    } else {
      staging = LinearizeThrottler::StagingReservation(
          client->AllocateForDelinearizationAsync(staging_bytes,
                                                  raw_buffer->memory_space()));
    }
  }

  AsyncWorkRunner* runner =
      client->GetLinearizeWorkRunner(raw_buffer->memory_space());
  tsl::RCReference<tsl::AsyncValue> staging_ready = staging.CopyRCRef();
  runner->ExecuteWhenReady(
      {std::move(staging_ready)},
      [runner, plan = std::move(plan), host_ptr, total_chunks, num_stages,
       slot_bytes, prefix_bytes, tail_pad_bytes,
       dynamic_sizes = absl::InlinedVector<uint32_t, 4>(dynamic_sizes.begin(),
                                                        dynamic_sizes.end()),
       context_id, staging = std::move(staging),
       raw_buffer = std::move(raw_buffer), dma_promise = std::move(dma_promise),
       on_host_done = std::move(on_host_done)]() mutable {
        absl::StatusOr<tsl::AsyncValueRef<PjRtStagingBuffer>> staging_buf =
            std::move(staging).Allocate();
        auto transfer = std::make_shared<PipelinedChunkedTransfer>(
            runner, std::move(plan), host_ptr, total_chunks, num_stages,
            slot_bytes, prefix_bytes, tail_pad_bytes, std::move(dynamic_sizes),
            context_id,
            staging_buf.ok()
                ? *std::move(staging_buf)
                : tsl::MakeErrorAsyncValueRef(staging_buf.status()),
            std::move(raw_buffer), std::move(dma_promise),
            std::move(on_host_done));
        transfer->Start(transfer, num_stages);
      });
}

// Returns a direct host span covering `[0, size)` if `raw_buffer` is contiguous
// in host memory (`GetHostPointer() != nullptr` or a single-chunk
// `SwapRawBuffer`), or `std::nullopt` otherwise. The returned span remains
// valid only while `raw_buffer` is alive.
std::optional<absl::Span<uint8_t>> GetInPlaceHostSpan(
    const PjRtRawBufferRef& raw_buffer ABSL_ATTRIBUTE_LIFETIME_BOUND,
    size_t size) {
  if (void* host_ptr = raw_buffer->GetHostPointer(); host_ptr != nullptr) {
    return absl::Span<uint8_t>(static_cast<uint8_t*>(host_ptr), size);
  }
  if (auto* const swap_buffer = raw_buffer->down_cast<SwapRawBuffer>();
      swap_buffer != nullptr) {
    return swap_buffer->GetContiguousSpan(/*offset=*/0, size);
  }
  return std::nullopt;
}

bool IsInPlaceLinearizeDest(const PjRtRawBufferRef& raw_buffer,
                            absl::Span<const uint8_t> staging_data) {
  std::optional<absl::Span<uint8_t>> direct =
      GetInPlaceHostSpan(raw_buffer, staging_data.size());
  // For 0-byte transfers, skipping `CopyRawHostToDeviceAndReturnEvent` is
  // always safe (and `linearized` still fires any host-buffer callback on
  // destruction).
  return direct.has_value() &&
         (staging_data.empty() || direct->data() == staging_data.data());
}

bool IsSwapMemorySpace(const PjRtMemorySpace* memory_space) {
  return memory_space != nullptr &&
         memory_space->kind_id() == SwapMemorySpace::kKindId;
}

LinearizeThrottler::StagingReservation CreateUnpinnedStagingReservation(
    size_t size) {
  auto vec = std::make_unique<std::vector<uint8_t>>(size);
  absl::Span<uint8_t> span = absl::MakeSpan(*vec);
  return LinearizeThrottler::StagingReservation(
      PjRtStagingBuffer::Create(span, [vec = std::move(vec)]() {}));
}

bool IsSameLayoutUnpackedUntiledH2D(
    const Shape& host_shape,
    std::optional<absl::Span<int64_t const>> host_byte_strides,
    const Shape& device_shape) {
  if (!device_shape.IsArray() || !device_shape.has_layout() ||
      !device_shape.layout().tiles().empty() || !host_shape.IsArray() ||
      host_shape.dimensions() != device_shape.dimensions() ||
      ShapeUtil::ElementSizeInBits(device_shape) !=
          primitive_util::ByteWidth(device_shape.element_type()) * 8) {
    return false;
  }
  std::optional<absl::InlinedVector<int64_t, 4>> device_strides =
      ShapeUtil::UnpackedByteStrides(device_shape);
  if (!device_strides.has_value()) {
    return false;
  }
  if (host_byte_strides.has_value() && !host_byte_strides->empty()) {
    return *host_byte_strides == absl::MakeConstSpan(*device_strides);
  }
  if (!host_shape.has_layout()) {
    return false;
  }
  std::optional<absl::InlinedVector<int64_t, 4>> input_strides =
      ShapeUtil::UnpackedByteStrides(host_shape);
  return input_strides.has_value() && *input_strides == *device_strides;
}

}  // namespace

PjRtDynamicShapeKind CommonPjRtClient::GetDynamicShapeKind(
    int memory_space_kind_id) const {
  if (!IsTpuId(platform_id()) ||
      UnpinnedHostMemorySpace::kKindId == memory_space_kind_id) {
    return PjRtDynamicShapeKind::kSuffix;
  }
  return PjRtDynamicShapeKind::kPrefix;
}

bool CommonPjRtClient::SupportsPredeterminedError(
    PjRtMemorySpace* memory_space) const {
  return supports_predetermined_error() &&
         memory_space->kind_id() != UnpinnedHostMemorySpace::kKindId &&
         !IsSwapMemorySpace(memory_space);
}

absl::StatusOr<xla::Shape> CommonPjRtClient::UpdateLayoutForDynamicShapes(
    int memory_space_kind_id, xla::Shape shape) const {
  ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* topology,
                   GetTopologyDescription());
  return topology->UpdateLayoutForDynamicShapes(memory_space_kind_id,
                                                std::move(shape));
}

absl::StatusOr<std::unique_ptr<HloCostAnalysis>>
CommonPjRtClient::GetHloCostAnalysis() const {
  absl::StatusOr<const PjRtTopologyDescription*> topology =
      GetTopologyDescription();
  if (topology.ok()) {
    absl::StatusOr<std::unique_ptr<HloCostAnalysis>> analysis =
        (*topology)->GetHloCostAnalysis();
    if (!absl::IsUnimplemented(analysis.status())) {
      return analysis;
    }
  }
  return std::make_unique<HloCostAnalysis>(
      [](const xla::Shape& shape) -> int64_t {
        if (shape.IsTuple()) {
          return ShapeUtil::TupleElementCount(shape) * sizeof(uint32_t);
        }
        auto result = PjRtGetOnDeviceBytesCount(shape);
        CHECK_OK(result.status()) << shape.ToString(true);
        return *result;
      });
}

bool CommonPjRtClient::IsOnCpu(PjRtMemorySpace* memory_space) {
  auto topology = GetTopologyDescription();
  CHECK_OK(topology.status());
  return (*topology)->IsMemorySpaceOnCpu(memory_space->kind_id());
}

bool CommonPjRtClient::BufferFromHostBufferSupportsZeroCopy(
    const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
    std::optional<absl::Span<int64_t const>> byte_strides, const Shape& shape,
    PjRtMemorySpace* memory_space, const Layout* device_layout) const {
  if (IsSwapMemorySpace(memory_space)) {
    return false;
  }
  if (!IsCpuId(platform_id()) &&
      memory_space->kind_id() != UnpinnedHostMemorySpace::kKindId) {
    return false;
  }
  if (byte_strides && !HasMajorToMinorLayout(type, dims, *byte_strides)) {
    return false;
  }
  // Packed arrays are unpacked on host and packed on device.
  if (primitive_util::IsSubByteNonPredType(type)) {
    return false;
  }
  if (shape.has_layout() &&
      !LayoutUtil::IsMonotonicWithDim0Major(shape.layout())) {
    return false;
  }

  // If the input buffer has a default layout and is sufficiently aligned, we
  // can simply point to the input array's data without any further copies. At
  // the time of writing we require a 16-byte alignment because XLA may generate
  // code which requires it.
  if ((absl::bit_cast<std::uintptr_t>(data) & (cpu::MinAlign() - 1)) != 0) {
    return false;
  }
  return true;
}

HostMemoryAllocator* CommonPjRtClient::GetHostMemoryAllocator() const {
  return host_memory_allocator_;
}

absl::Status CommonPjRtClient::DmaMap(void* data, size_t buffer_size) {
  return raw_client()->DmaMap(data, buffer_size);
}

absl::Status CommonPjRtClient::DmaUnmap(void* data) {
  return raw_client()->DmaUnmap(data);
}

tsl::AsyncValueRef<PjRtStagingBuffer>
CommonPjRtClient::AllocateForDelinearizationAsync(
    size_t size, PjRtMemorySpace* memory_space) {
  if (linearize_throttler() != nullptr && !IsSwapMemorySpace(memory_space)) {
    PjRtDevice* device = memory_space->devices()[0];
    return linearize_throttler()->AllocateForDelinearizationAsync(
        size, raw_client()->GetNumaNode(device->local_device_id()),
        device->local_device_id());
  }
  if (size == 0) {
    return PjRtStagingBuffer::Create(absl::Span<uint8_t>(), []() {});
  }
  void* ptr = malloc(size);
  if (ptr == nullptr) {
    return tsl::MakeErrorAsyncValueRef(absl::ResourceExhaustedError(
        absl::StrCat("Failed to allocate staging buffer of size ", size)));
  }
  absl::Span<uint8_t> span(static_cast<uint8_t*>(ptr), size);
  return PjRtStagingBuffer::Create(span, [ptr]() { free(ptr); });
}

static void DelinearizeWhenReady(
    CommonPjRtClient* client,
    tsl::AsyncValueRef<PjRtStagingBuffer> staging_buffer,
    PjRtMemorySpace* memory_space, const Shape& shape,
    MutableLiteralBase* literal, tsl::Promise<void> promise) {
  tsl::Context context(tsl::ContextKind::kThread);
  staging_buffer.AndThen([client, staging_buffer, memory_space, shape, literal,
                          context = std::move(context),
                          promise = std::move(promise)]() mutable {
    if (auto* error = staging_buffer.GetErrorIfPresent()) {
      promise.Set(*error);
      return;
    }
    auto run_delinearize = [client, staging_buffer, memory_space, shape,
                            literal, context = std::move(context),
                            promise = std::move(promise)]() mutable {
      tsl::WithContext wc(context);
      absl::Span<const uint8_t> input_data = staging_buffer->const_data();
      absl::Status status =
          client->Delinearize(input_data, shape, literal, memory_space);
      staging_buffer.reset();
      promise.Set(status);
    };
    AsyncWorkRunner* runner = client->GetLinearizeWorkRunner(memory_space);
    if (runner != nullptr) {
      runner->Execute(std::move(run_delinearize));
    } else {
      run_delinearize();
    }
  });
}

tsl::AsyncValueRef<PjRtStagingBuffer>
CommonPjRtClient::CreateStagingForZeroCopyLinearize(
    const void* data, const xla::Shape& device_shape,
    PjRtMemorySpace* memory_space,
    absl::AnyInvocable<void() &&> on_done_with_host_buffer) {
  auto size_or = GetDmaByteCount(device_shape);
  if (!size_or.ok()) {
    return tsl::MakeErrorAsyncValueRef(size_or.status());
  }
  if (linearize_throttler() != nullptr && !IsSwapMemorySpace(memory_space)) {
    return linearize_throttler()->CreateFromData(
        data, *size_or, std::move(on_done_with_host_buffer));
  }
  absl::Span<uint8_t> span(
      const_cast<uint8_t*>(static_cast<const uint8_t*>(data)), *size_or);
  return PjRtStagingBuffer::Create(span, std::move(on_done_with_host_buffer));
}

absl::StatusOr<LinearizeThrottler::StagingReservation>
CommonPjRtClient::AllocateLinearizeDest(bool sync, size_t size,
                                        PjRtRawBufferRef dest_buffer) {
  if (std::optional<absl::Span<uint8_t>> direct =
          GetInPlaceHostSpan(dest_buffer, size);
      direct.has_value()) {
    return LinearizeThrottler::StagingReservation(PjRtStagingBuffer::Create(
        *direct, [dest_buffer = std::move(dest_buffer)]() {}));
  }
  PjRtMemorySpace* memory_space = dest_buffer->memory_space();
  if (IsSwapMemorySpace(memory_space)) {
    return CreateUnpinnedStagingReservation(size);
  }
  CHECK_EQ(memory_space->devices().size(), 1);
  PjRtDevice* device = memory_space->devices()[0];
  if (linearize_throttler() != nullptr) {
    return linearize_throttler()->AllocateStagingDest(
        sync, size, dest_buffer,
        raw_client()->GetNumaNode(device->local_device_id()),
        device->local_device_id());
  }
  if (HostMemoryAllocator* allocator = GetHostMemoryAllocator();
      allocator != nullptr) {
    HostMemoryAllocator::AllocateOptions alloc_opts;
    alloc_opts.numa_node = raw_client()->GetNumaNode(device->local_device_id());
    alloc_opts.local_device_id = device->local_device_id();
    HostMemoryAllocator::OwnedPtr staging_buffer =
        allocator->Allocate(size, alloc_opts);
    if (size > 0 && staging_buffer == nullptr) {
      return ResourceExhausted(
          "Failed to allocate a %d-byte pinned host staging buffer for a "
          "host-to-device transfer. The pinned host pool may be exhausted or "
          "fragmented (see XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB), or the "
          "underlying pinned allocation failed; check earlier allocator "
          "warnings for the root cause.",
          size);
    }
    absl::Span<uint8_t> span(staging_buffer.get(), size);
    return LinearizeThrottler::StagingReservation(PjRtStagingBuffer::Create(
        span, [staging_buffer = std::move(staging_buffer)]() {}));
  }
  return CreateUnpinnedStagingReservation(size);
}

absl::StatusOr<LinearizeThrottler::StagingReservation>
CommonPjRtClient::AllocateLinearizeDest(bool sync,
                                        const xla::Shape& device_shape,
                                        absl::Span<const int64_t> byte_strides,
                                        PjRtRawBufferRef dest_buffer) {
  PjRtMemorySpace* memory_space = dest_buffer->memory_space();
  ABSL_ASSIGN_OR_RETURN(size_t size, GetOnDeviceBytesCount(memory_space->kind_id(),
                                                      device_shape));
  // TODO(parkers): Compute staging_size consistently for all backends and also
  // fix tpu linearization not to rely on byte_strides.
  if (device_shape.is_static() &&
      !(device_shape.has_layout() &&
        device_shape.layout().dynamic_shape_metadata_prefix_bytes() != 0) &&
      (byte_strides.empty() ||
       byte_strides[0] ==
           primitive_util::ByteWidth(device_shape.element_type()))) {
    ABSL_ASSIGN_OR_RETURN(int64_t dma_size, GetDmaByteCount(device_shape));
    size = std::min<size_t>(dma_size, size);
  }
  return AllocateLinearizeDest(sync, size, std::move(dest_buffer));
}

std::shared_ptr<TransposePlan> CommonPjRtClient::CreateChunkedTransposePlan(
    bool is_h2d, const Shape& host_shape,
    std::optional<absl::Span<int64_t const>> host_byte_strides,
    const Shape& device_shape) {
  if (chunked_transfer_target_bytes_ <= 0) {
    return nullptr;
  }
  // Keep same-layout unpacked GPU H2D transfers on the existing single-buffer
  // staging path until chunked same-layout H2D is evaluated separately
  // (same-layout non-sub-byte D2H already uses ShouldDoDirectTransfer).
  if (is_h2d && IsGpuId(platform_id()) &&
      IsSameLayoutUnpackedUntiledH2D(host_shape, host_byte_strides,
                                     device_shape)) {
    return nullptr;
  }
  int64_t offset_alignment =
      std::max<int64_t>(1, raw_client()->GetDmaHostAlignment());
  if (absl::StatusOr<size_t> dev_align =
          raw_client()->GetDeviceAddressAlignment();
      dev_align.ok()) {
    offset_alignment = std::max<int64_t>(offset_alignment, *dev_align);
  }
  int64_t size_alignment = offset_alignment;
  if (std::optional<size_t> size_align = raw_client()->GetDmaSizeAlignment()) {
    size_alignment = std::max<int64_t>(size_alignment, *size_align);
  }
  return TiledLinearizer::CreateChunkedTransposePlan(
      is_h2d, host_shape, host_byte_strides, device_shape,
      chunked_transfer_target_bytes_, offset_alignment, size_alignment,
      /*split_wide_elements_into_32bit_planes=*/IsTpuId(platform_id()));
}

AsyncWorkRunner* CommonPjRtClient::GetLinearizeWorkRunner(
    const PjRtMemorySpace* memory_space) const {
  const int numa_node =
      raw_client_->GetNumaNode(memory_space->devices()[0]->local_device_id());
  if (numa_node >= 0 &&
      static_cast<size_t>(numa_node) < linearize_work_runners_.size()) {
    DCHECK(linearize_work_runners_[numa_node] != nullptr);
    return linearize_work_runners_[numa_node].get();
  }
  return async_work_runner();
}

// Validates `dynamic_sizes` against `device_shape` and `metadata_size` before
// H2D linearization: requires `dynamic_sizes` to be empty when
// `metadata_size == 0`, and otherwise checks rank, metadata capacity, exact
// match on static dims, upper bounds on dynamic dims, and INT32_MAX range.
static absl::Status ValidateDynamicSizes(
    const Shape& device_shape, absl::Span<const uint32_t> dynamic_sizes,
    int64_t metadata_size) {
  if (metadata_size == 0) {
    if (!dynamic_sizes.empty()) {
      return absl::InvalidArgumentError(
          "dynamic_sizes must be empty when metadata is not required");
    }
    return absl::OkStatus();
  }
  absl::Span<const int64_t> dims = device_shape.dimensions();
  if (dynamic_sizes.size() != dims.size()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("dynamic_sizes size (%d) must match device_shape "
                        "dimensions size (%d) "
                        "when metadata is required",
                        dynamic_sizes.size(), dims.size()));
  }
  if (metadata_size < 0 || static_cast<size_t>(metadata_size) <
                               dynamic_sizes.size() * sizeof(int32_t)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Metadata size (%d) is too small for %d dynamic dimension sizes",
        metadata_size, dynamic_sizes.size()));
  }
  for (int i = 0; i < dims.size(); ++i) {
    if (!device_shape.is_dynamic_dimension(i)) {
      if (dynamic_sizes[i] != dims[i]) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Dynamic size %u of static dimension %d does not match its "
            "dimension size %d",
            dynamic_sizes[i], i, dims[i]));
      }
    } else if (dynamic_sizes[i] > dims[i]) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Dynamic size %u of dimension %d exceeds its "
                          "bound %d",
                          dynamic_sizes[i], i, dims[i]));
    }
    if (dynamic_sizes[i] >
        static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Dynamic size %u of dimension %d exceeds INT32_MAX",
                          dynamic_sizes[i], i));
    }
  }
  return absl::OkStatus();
}

absl::Status CommonPjRtClient::Linearize(
    absl::Span<uint8_t> dest, const void* data,
    absl::Span<const int64_t> byte_strides, const Shape& device_shape,
    absl::Span<const uint32_t> dynamic_sizes, PjRtMemorySpace* memory_space) {
  PjRtDynamicShapeKind layout_kind =
      memory_space != nullptr ? GetDynamicShapeKind(memory_space->kind_id())
                              : GetPjRtDynamicShapeKind(device_shape);
  auto requirements =
      PjRtShapeAndMetadataTransferRequirements::Get(device_shape, layout_kind);

  const bool use_tiled_linearizer =
      tiled_linearizer_options_.has_value() && IsTpuId(platform_id()) &&
      (memory_space == nullptr ||
       memory_space->kind_id() != UnpinnedHostMemorySpace::kKindId) &&
      (dynamic_sizes.empty() || layout_kind == PjRtDynamicShapeKind::kPrefix);

  absl::Span<const int64_t> dims = device_shape.dimensions();
  // TiledLinearizer treats an empty `dynamic_sizes` with no `memory_space`
  // (e.g. `ToDeviceLayout`) as array-only linearization without prefix bytes.
  const int64_t metadata_size =
      (use_tiled_linearizer && memory_space == nullptr && dynamic_sizes.empty())
          ? 0
          : requirements.metadata_size;
  ABSL_RETURN_IF_ERROR(
      ValidateDynamicSizes(device_shape, dynamic_sizes, metadata_size));

  if (use_tiled_linearizer) {
    tsl::profiler::TraceMe traceme("XlaLinearize");
    ABSL_ASSIGN_OR_RETURN(std::optional<Shape> shrunk_shape,
                     ResolveRuntimeDeviceShape(*this, device_shape,
                                               dynamic_sizes, memory_space));
    const Shape& runtime_shape = shrunk_shape ? *shrunk_shape : device_shape;
    if (ShapeUtil::IsZeroElementArray(runtime_shape)) {
      if (metadata_size > 0) {
        if (dest.size() < static_cast<size_t>(metadata_size)) {
          return absl::InvalidArgumentError(absl::StrFormat(
              "Destination buffer size (%d) is too small for metadata (%d)",
              dest.size(), metadata_size));
        }
        WriteMetadataPrefix(dest.data(), metadata_size, dynamic_sizes);
      }
      if (dest.size() > static_cast<size_t>(metadata_size)) {
        // TODO(phawkins): Stop zero-filling the unused bounded tail once TPU
        // dynamic programs don't read unwritten memory past the shrunk runtime
        // extent (e.g., 4 KiB metadata loads and pipelined 1D copies).
        std::fill(dest.begin() + metadata_size, dest.end(), 0);
      }
      raw_client()->RecordLinearizeBytes(/*is_h2d=*/true, dest.size());
      return absl::OkStatus();
    }
    absl::InlinedVector<int64_t, 4> strides;
    if (byte_strides.empty() && !dims.empty()) {
      // Default host strides follow the bounded `device_shape`, while
      // `host_shape` below uses the shrunk `runtime_shape` extents.
      strides.resize(dims.size());
      ABSL_RETURN_IF_ERROR(ShapeUtil::ByteStrides(
          ShapeUtil::MakeShape(device_shape.element_type(), dims),
          absl::MakeSpan(strides)));
      byte_strides = strides;
    }
    Shape host_shape = ShapeUtil::MakeShape(runtime_shape.element_type(),
                                            runtime_shape.dimensions());
    const size_t runtime_bytes =
        metadata_size + ShapeUtil::ArraySize(runtime_shape);
    absl::Span<uint8_t> runtime_dest =
        dest.first(std::min(dest.size(), runtime_bytes));
    ABSL_RETURN_IF_ERROR(TiledLinearizer::LinearizeUsingTransposeInto(
        runtime_dest, data, host_shape, byte_strides, runtime_shape.layout(),
        /*set_padding_to_nan=*/false, dynamic_sizes,
        *tiled_linearizer_options_));
    if (dest.size() > runtime_dest.size()) {
      // TODO(phawkins): Stop zero-filling the unused bounded tail once TPU
      // dynamic programs don't read unwritten memory past the shrunk runtime
      // extent.
      std::fill(dest.begin() + runtime_dest.size(), dest.end(), 0);
    }
    raw_client()->RecordLinearizeBytes(/*is_h2d=*/true, dest.size());
    return absl::OkStatus();
  }

  if (dest.size() < requirements.size) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Destination buffer size (%d) is too small for "
                        "linearized data and metadata (%d)",
                        dest.size(), requirements.size));
  }

  absl::InlinedVector<int64_t, 4> converted_dynamic_sizes;
  if (requirements.metadata_size > 0) {
    converted_dynamic_sizes.assign(dynamic_sizes.begin(), dynamic_sizes.end());
    dims = converted_dynamic_sizes;

    uint8_t* metadata_dest = dest.data() + requirements.metadata_offset;
    for (int i = 0; i < dims.size(); ++i) {
      int32_t dynamic_size = static_cast<int32_t>(dynamic_sizes[i]);
      std::memcpy(metadata_dest + i * sizeof(int32_t), &dynamic_size,
                  sizeof(dynamic_size));
    }
  }

  absl::Span<uint8_t> array_dest =
      dest.subspan(requirements.array_offset, requirements.array_size);

  absl::InlinedVector<int64_t, 4> permutation(dims.size());
  absl::c_reverse_copy(device_shape.layout().minor_to_major(),
                       permutation.begin());
  TransposePlan::Options options;
  PrimitiveType type = device_shape.element_type();
  options.elem_size_in_bytes = primitive_util::ByteWidth(type);
  options.dims = dims;
  options.permutation = permutation;
  if (!byte_strides.empty()) {
    options.input_striding = TransposePlan::Striding{byte_strides};
  }

  bool should_pack = device_shape.layout().element_size_in_bits() != 0 &&
                     device_shape.layout().element_size_in_bits() <
                         primitive_util::ByteWidth(type) * 8;
  if (should_pack) {
    options.dest_bits_per_element = primitive_util::BitWidth(type);
  }
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<TransposePlan> transpose,
                   GetTransposePlan(options));

  transpose->Execute(data, array_dest.data());
  return absl::OkStatus();
}

absl::StatusOr<DeviceAssignment> CommonPjRtClient::GetDefaultDeviceAssignment(
    int num_replicas, int num_partitions) const {
  return GetDefaultDeviceAssignment(num_replicas, std::nullopt, num_partitions,
                                    nullptr);
}

absl::StatusOr<DeviceAssignment> CommonPjRtClient::GetDefaultDeviceAssignment(
    int num_replicas, std::optional<int> num_replicas_per_slice,
    int num_partitions,
    const MultiSliceConfigInterface* multi_slice_config) const {
  ABSL_ASSIGN_OR_RETURN(auto* topology, GetTopologyDescription());
  return topology->GetDefaultDeviceAssignment(
      process_index(), num_replicas, num_replicas_per_slice, num_partitions,
      multi_slice_config);
}

absl::StatusOr<PjRtExecutableRef> CommonPjRtClient::Compile(
    const XlaComputation& computation, CompileOptions options) {
  ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* topology,
                   GetTopologyDescription());
  return PjRtCompile(options, computation, *topology, this);
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
CommonPjRtClient::CompileAndLoad(const XlaComputation& computation,
                                 CompileOptions options) {
  ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* topology,
                   GetTopologyDescription());
  ABSL_ASSIGN_OR_RETURN(PjRtExecutableRef executable,
                   PjRtCompile(options, computation, *topology, this));
  return Load(std::move(executable), LoadOptions());
}

absl::StatusOr<PjRtExecutableRef> CommonPjRtClient::Compile(
    MaybeOwningMlirModule module, CompileOptions options) {
  ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* topology,
                   GetTopologyDescription());
  return PjRtCompile(options, std::move(module), *topology, this);
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
CommonPjRtClient::CompileAndLoad(MaybeOwningMlirModule module,
                                 CompileOptions options) {
  ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* topology,
                   GetTopologyDescription());
  bool is_async_compile = enable_async_compilation();
  if (options.multi_slice_config != nullptr) {
    is_async_compile = false;
  }
  if (!is_async_compile) {
    ABSL_ASSIGN_OR_RETURN(PjRtExecutableRef executable,
                     PjRtCompile(options, std::move(module), *topology, this));
    return Load(std::move(executable), LoadOptions());
  }

  LoadOptions load_options;
  std::shared_ptr<DeviceAssignment> device_assignment;
  int num_replicas;
  int num_partitions;
  ABSL_RETURN_IF_ERROR(ParseDeviceAssignmentCompileOptions(
      options.compile_portable_executable, &options.executable_build_options,
      [this, &options](int num_replicas, int num_partitions) {
        return GetDefaultDeviceAssignment(
            num_replicas, /*num_replicas_per_slice=*/std::nullopt,
            num_partitions, options.multi_slice_config.get());
      },
      &num_replicas, &num_partitions, &device_assignment));

  std::vector<PjRtLoadedExecutable::LogicalDeviceIds>
      addressable_device_logical_ids;
  std::vector<PjRtDevice*> addressable_devices;
  ABSL_RETURN_IF_ERROR(ResolveAddressableDevices(
      /*executable=*/nullptr, options, addressable_device_logical_ids,
      addressable_devices, device_assignment, load_options));
  ABSL_ASSIGN_OR_RETURN(PjRtExecutableLoadStateRef load_state,
                   raw_client()->MakeLoadState(load_options));

  ABSL_ASSIGN_OR_RETURN(auto info,
                   InferDispatchInfo(topology, module.mlir_module(), options,
                                     std::move(device_assignment),
                                     std::move(addressable_device_logical_ids),
                                     std::move(addressable_devices),
                                     options.parameter_is_tupled_arguments));
  if (info.device_assignment != nullptr &&
      info.device_assignment->replica_count() == 1 &&
      info.device_assignment->computation_count() == 1) {
    bool dump_hlo_snapshots =
        options.executable_build_options.has_debug_options()
            ? options.executable_build_options.debug_options()
                  .xla_dump_hlo_snapshots()
            : GetDebugOptionsFromFlags().xla_dump_hlo_snapshots();
    for (const auto& [key, value] : options.env_option_overrides) {
      if (key == "xla_dump_hlo_snapshots") {
        if (const bool* b = std::get_if<bool>(&value)) {
          dump_hlo_snapshots = *b;
        } else if (const std::string* s = std::get_if<std::string>(&value)) {
          if (*s == "True" || *s == "False") {
            dump_hlo_snapshots = (*s == "True");
          }
        }
      }
    }
    info.dump_hlo_snapshots = dump_hlo_snapshots;
  }

  auto make_executable = [this, topology, module = std::move(module),
                          options = std::move(options), load_state]() mutable
      -> absl::StatusOr<tsl::AsyncValueRef<PjRtExecutable>> {
    tsl::profiler::TraceMe trace("CommonPjRtClient::CompileAndLoadAsync");
    ABSL_ASSIGN_OR_RETURN(
        PjRtExecutableRef executable,
        PjRtCompile(options, std::move(module), *topology, /*client=*/this));

    tsl::profiler::TraceMe trace2("CommonPjRtClient::LoadAsync");
    if (IsEarlyExitCompilation(options)) {
      return InvalidArgument(
          "Executable compiled with xla_early_exit_with_layouts cannot be "
          "loaded.");
    }

    // Reject the executable if the ABI version is not compatible.
    if (!IsGpuId(platform_id())) {
      absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>>
          runtime_abi_version = RuntimeAbiVersion();
      if (!absl::IsUnimplemented(runtime_abi_version.status())) {
        ABSL_RETURN_IF_ERROR(runtime_abi_version.status());
        ABSL_ASSIGN_OR_RETURN(
            std::unique_ptr<PjRtExecutableAbiVersion> executable_abi_version,
            executable->GetAbiVersion());
        ABSL_RETURN_IF_ERROR(
            (*runtime_abi_version)->IsCompatibleWith(*executable_abi_version));
      }
    }

    ABSL_RETURN_IF_ERROR(load_state->Preload(executable.get()));
    return raw_client()->ToAsyncExecutable(std::move(executable));
  };

  auto [async_executable, fulfill_cb] =
      raw_client()->CreateLinkedExecutablePromise();

  async_work_runner()->Execute(
      [fulfill_cb = std::move(fulfill_cb),
       make_executable = std::move(make_executable)]() mutable {
        std::move(fulfill_cb)(std::move(make_executable)());
      });

  auto loaded_executable = std::make_unique<CommonPjRtLoadedExecutable>(
      this, std::move(async_executable), std::move(info),
      std::move(load_state));

  return std::unique_ptr<PjRtLoadedExecutable>(std::move(loaded_executable));
}

absl::StatusOr<PjRtExecutableRef>
CommonPjRtClient::DeserializeExecutableInternal(
    riegeli::Any<riegeli::Reader*> reader,
    std::optional<CompileOptions> options, bool for_load) {
  tsl::profiler::TraceMe traceme("CommonPjRtClient::DeserializeExecutable");
  VLOG(1) << "CommonPjRtClient::DeserializeExecutable";
  ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* topology,
                   GetTopologyDescription());
  DeserializeExecutableOptions deserialize_options;
  deserialize_options.compatibility_check =
      executable_compatibility_check_on_deserialization();
  // An unloaded executable keeps all of its compiler metadata so that it can
  // still be inspected and serialized again.
  if (for_load) {
    deserialize_options.compiler_metadata_on_load = compiler_metadata_on_load();
  }
  return PjRtDeserializeExecutable(*topology, std::move(reader),
                                   std::move(options), deserialize_options);
}

absl::StatusOr<PjRtExecutableRef> CommonPjRtClient::DeserializeExecutable(
    absl::string_view serialized, std::optional<CompileOptions> options) {
  return DeserializeExecutableInternal(
      std::make_unique<riegeli::StringReader<>>(serialized), std::move(options),
      /*for_load=*/false);
}
absl::StatusOr<PjRtExecutableRef> CommonPjRtClient::DeserializeExecutable(
    const absl::Cord& serialized, std::optional<CompileOptions> options) {
  return DeserializeExecutableInternal(
      std::make_unique<riegeli::CordReader<>>(&serialized), std::move(options),
      /*for_load=*/false);
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
CommonPjRtClient::LoadSerializedExecutable(
    absl::string_view serialized, std::optional<CompileOptions> options,
    const LoadOptions& load_options) {
  ABSL_ASSIGN_OR_RETURN(auto executable,
                   DeserializeExecutableInternal(
                       std::make_unique<riegeli::StringReader<>>(serialized),
                       std::move(options), /*for_load=*/true));
  return LoadInternal(std::move(executable), load_options,
                      dump_on_deserialize());
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
CommonPjRtClient::LoadSerializedExecutable(
    const absl::Cord& serialized, std::optional<CompileOptions> options,
    const LoadOptions& load_options) {
  ABSL_ASSIGN_OR_RETURN(auto executable,
                   DeserializeExecutableInternal(
                       std::make_unique<riegeli::CordReader<>>(&serialized),
                       std::move(options), /*for_load=*/true));
  return LoadInternal(std::move(executable), load_options,
                      dump_on_deserialize());
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>> CommonPjRtClient::Load(
    PjRtExecutableRef executable, const LoadOptions& load_options) {
  auto loaded_executable =
      LoadInternal(std::move(executable), load_options, /*dump=*/false);
  raw_client()->RecordMemoryStats();
  return loaded_executable;
}

absl::Status CommonPjRtClient::ResolveAddressableDevices(
    PjRtExecutableInterface* executable, const CompileOptions& compile_options,
    std::vector<PjRtLoadedExecutable::LogicalDeviceIds>&
        addressable_device_logical_ids,
    std::vector<PjRtDevice*>& addressable_devices,
    std::shared_ptr<DeviceAssignment>& device_assignment,
    const LoadOptions& load_options) {
  const MultiSliceConfigInterface* multi_slice_config =
      load_options.multi_slice_config != nullptr
          ? load_options.multi_slice_config
          : compile_options.multi_slice_config.get();
  // Find devices that are addressable by this client/task.
  if (device_assignment != nullptr) {
    if (load_options.computation_origin.has_value() &&
        multi_slice_config != nullptr) {
      return Unimplemented(
          "Execution on subslices not supported with megascale!");
    }
    int num_replicas = device_assignment->replica_count();
    int num_partitions = device_assignment->computation_count();
    // Do not reserve the output vectors: only local devices are appended, and
    // callers move both vectors into the loaded executable, retaining unused
    // capacity for its lifetime.
    for (int replica = 0; replica < num_replicas; ++replica) {
      for (int partition = 0; partition < num_partitions; ++partition) {
        int64_t raw_device_id = (*device_assignment)(replica, partition);
        GlobalDeviceId device_id;
        if (multi_slice_config != nullptr) {
          ABSL_ASSIGN_OR_RETURN(
              std::optional<GlobalDeviceId> slice_local_device_id,
              multi_slice_config->GetSliceLocalDeviceId(raw_device_id));
          if (!slice_local_device_id.has_value()) {
            VLOG(3) << "Device on non-local slice: " << raw_device_id;
            continue;
          }
          device_id = *slice_local_device_id;
        } else if (load_options.computation_origin.has_value()) {
          ABSL_ASSIGN_OR_RETURN(device_id, raw_client()->TranslateSubsliceDeviceId(
                                          raw_device_id, executable,
                                          *load_options.computation_origin));
        } else {
          device_id = GlobalDeviceId(raw_device_id);
        }
        // TODO(parkers): remove this dependence on CPU's UnpackCpuProcessIndex.
        if (IsCpuId(platform_id()) &&
            UnpackCpuProcessIndex(device_id) != process_index()) {
          VLOG(3) << "Non-local device: " << device_id;
          continue;
        }

        ABSL_ASSIGN_OR_RETURN(PjRtDevice * device, LookupDevice(device_id));
        if (device->process_index() != process_index()) {
          VLOG(3) << "Non-local device: " << device_id;
          continue;
        }
        PjRtLoadedExecutable::LogicalDeviceIds logical_device_ids;
        logical_device_ids.replica = replica;
        logical_device_ids.partition = partition;
        addressable_device_logical_ids.push_back(std::move(logical_device_ids));
        addressable_devices.push_back(device);
      }
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
CommonPjRtClient::LoadInternal(PjRtExecutableRef executable,
                               const LoadOptions& load_options, bool dump) {
  ABSL_ASSIGN_OR_RETURN(CompileOptions compile_options,
                   executable->GetCompileOptions());
  // TODO(parkers): Apply options overrides consistently.
  if (!IsTpuId(platform_id())) {
    ABSL_RETURN_IF_ERROR(compile_options.ApplyAllOptionOverrides());
  }
  return LoadInternal(executable, std::move(compile_options), nullptr,
                      load_options, dump);
}

absl::StatusOr<std::unique_ptr<PjRtLoadedExecutable>>
CommonPjRtClient::LoadInternal(
    PjRtExecutableRef executable, CompileOptions&& compile_options,
    std::shared_ptr<DeviceAssignment> device_assignment,
    const LoadOptions& load_options, bool dump) {
  tsl::profiler::TraceMe traceme("CommonPjRtClient::Load");
  VLOG(1) << "CommonPjRtClient::Load";

  ABSL_ASSIGN_OR_RETURN(const PjRtTopologyDescription* topology,
                   GetTopologyDescription());
  ABSL_ASSIGN_OR_RETURN(auto hlo_module, executable->GetHloModule());
  if (IsEarlyExitCompilation(compile_options)) {
    return InvalidArgument(
        "Executable compiled with xla_early_exit_with_layouts cannot be "
        "loaded.");
  }
  if (!IsGpuId(platform_id())) {
    absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>> runtime_abi_version =
        RuntimeAbiVersion();
    if (!absl::IsUnimplemented(runtime_abi_version.status())) {
      ABSL_RETURN_IF_ERROR(runtime_abi_version.status());
      ABSL_ASSIGN_OR_RETURN(
          std::unique_ptr<PjRtExecutableAbiVersion> executable_abi_version,
          executable->GetAbiVersion());
      ABSL_RETURN_IF_ERROR(
          (*runtime_abi_version)->IsCompatibleWith(*executable_abi_version));
    }
  }
  std::vector<PjRtLoadedExecutable::LogicalDeviceIds>
      addressable_device_logical_ids;
  std::vector<PjRtDevice*> addressable_devices;
  if (device_assignment == nullptr) {
    int num_replicas;
    int num_partitions;
    ABSL_RETURN_IF_ERROR(ParseDeviceAssignmentCompileOptions(
        compile_options.compile_portable_executable,
        &compile_options.executable_build_options,
        [this, topology, &compile_options](int num_replicas,
                                           int num_partitions) {
          return topology->GetDefaultDeviceAssignment(
              process_index(), num_replicas,
              /*num_replicas_per_slice=*/std::nullopt, num_partitions,
              compile_options.multi_slice_config.get());
        },
        &num_replicas, &num_partitions, &device_assignment));
  }

  ABSL_RETURN_IF_ERROR(ResolveAddressableDevices(
      executable.get(), compile_options, addressable_device_logical_ids,
      addressable_devices, device_assignment, load_options));
  ABSL_ASSIGN_OR_RETURN(PjRtExecutableLoadStateRef load_state,
                   raw_client()->MakeLoadState(load_options));
  ABSL_RETURN_IF_ERROR(load_state->Preload(executable.get()));
  const bool is_multi_slice =
      compile_options.multi_slice_config != nullptr ||
      !compile_options.serialized_multi_slice_config.empty();
  if (load_options.multi_slice_config != nullptr && is_multi_slice &&
      !addressable_devices.empty()) {
    ABSL_RETURN_IF_ERROR(load_state->SetupMultiSliceConfig(
        executable.get(), load_options.multi_slice_config));
  }
  const auto& ex_options = compile_options.executable_build_options;
  const bool xla_dump_hlo_unoptimized_snapshots =
      ex_options.has_debug_options() &&
      ex_options.debug_options().xla_dump_hlo_unoptimized_snapshots();
  if (dump) {
    VLOG(1) << "Dumping deserialized executable";
    // Override the debug_options() embedded in the module with those
    // explicitly passed in when deserializing. This allows options such as
    // --xla_dump_to to be changed. Does not quite match the naming convention
    // of the dump during compilation, which includes a backend-specific
    // prefix.
    DumpHloModuleIfEnabled(
        *hlo_module, kAfterOptimizationsDumpName,
        ex_options.has_debug_options() ? &ex_options.debug_options() : nullptr);
  }
  xla::Shape result_shape;
  if (IsGpuId(platform_id())) {
    // TODO(parkers): GPU isn't properly setting entry_computation_layout?
    result_shape = hlo_module->result_shape();
  } else {
    result_shape =
        hlo_module->entry_computation_layout().result_layout().shape();
  }
  absl::Span<const Shape> result_shapes =
      result_shape.IsTuple() ? absl::MakeSpan(result_shape.tuple_shapes())
                             : absl::MakeSpan(&result_shape, 1);
  for (auto& leaf_shape : result_shapes) {
    if (leaf_shape.IsTuple()) {
      return absl::InternalError(
          absl::StrCat("Nested tuples are not supported with "
                       "PjRtStreamExecutorClient. got: ",
                       result_shape.ToString()));
    }
  }

  for (int result_index : compile_options.individually_defined_output_indices) {
    if (result_index < 0 ||
        static_cast<size_t>(result_index) >= result_shapes.size()) {
      return InvalidArgument(
          "Individually defined output index %d is out of range for %d "
          "outputs",
          result_index, result_shapes.size());
    }
  }

  // TODO(parkers): get to the bottom of this...
  auto parameter_shapes =
      IsTpuId(platform_id())
          ? GetParameterShapes(hlo_module->entry_computation_layout())
          : GetParameterShapes(hlo_module->compute_computation_layout());
  if (IsTpuId(platform_id())) {
    auto canonicalize_shapes =
        [&](absl::Span<xla::Shape> shapes) -> absl::Status {
      for (xla::Shape& shape : shapes) {
        ABSL_ASSIGN_OR_RETURN(int kind_id, GetMemorySpaceKindForShape(shape));
        ABSL_ASSIGN_OR_RETURN(shape,
                         topology->MakeCanonicalShapeForMemorySpace(
                             kind_id, shape,
                             shape.has_layout() ? &shape.layout() : nullptr));
      }
      return absl::OkStatus();
    };
    ABSL_RETURN_IF_ERROR(canonicalize_shapes(
        result_shape.IsTuple()
            ? absl::MakeSpan(*result_shape.mutable_tuple_shapes())
            : absl::MakeSpan(&result_shape, 1)));
    ABSL_RETURN_IF_ERROR(canonicalize_shapes(absl::MakeSpan(parameter_shapes)));
    // `canonicalize_shapes` gives every dynamic shape the metadata prefix;
    // parameters read by `PadRealToStatic` have none.
    ABSL_RETURN_IF_ERROR(ClearPadRealToStaticParameterMetadataPrefixes(
        *hlo_module, absl::MakeSpan(parameter_shapes)));
  }
  using InputHloSnapshotBits =
      CommonPjRtLoadedExecutable::DispatchInfo::InputHloSnapshotBits;
  std::unique_ptr<InputHloSnapshotBits> input_hlo_snapshot_bits;
  if (xla_dump_hlo_unoptimized_snapshots) {
    if (std::optional<HloModuleProto> unoptimized_hlo_module_proto =
            executable->GetUnoptimizedHloModule()) {
      input_hlo_snapshot_bits =
          std::make_unique<InputHloSnapshotBits>(InputHloSnapshotBits{
              std::move(*unoptimized_hlo_module_proto),
              compile_options.executable_build_options.debug_options()});
    }
  }

  const bool is_single_device =
      device_assignment != nullptr
          ? (device_assignment->replica_count() == 1 &&
             device_assignment->computation_count() == 1)
          : (executable->num_replicas() == 1 &&
             executable->num_partitions() == 1);
  const DebugOptions& snapshot_debug_options =
      ex_options.has_debug_options() ? ex_options.debug_options()
                                     : hlo_module->config().debug_options();
  const bool dump_hlo_snapshots =
      is_single_device && snapshot_debug_options.xla_enable_dumping() &&
      snapshot_debug_options.xla_dump_hlo_snapshots() &&
      DumpingEnabledForHloModule(hlo_module->name(), snapshot_debug_options);

  ABSL_ASSIGN_OR_RETURN(
      auto dispatch_info,
      InferDispatchInfo(
          topology, std::move(parameter_shapes), std::move(result_shape),
          hlo_module->input_output_alias_config(), std::move(device_assignment),
          std::move(addressable_device_logical_ids),
          std::move(addressable_devices), nullptr,
          compile_options.parameter_is_tupled_arguments,
          std::move(input_hlo_snapshot_bits)));
  dispatch_info.dump_hlo_snapshots = dump_hlo_snapshots;
  if (dump_hlo_snapshots && ex_options.has_debug_options()) {
    dispatch_info.snapshot_debug_options =
        std::make_unique<DebugOptions>(ex_options.debug_options());
  }
  // TODO(parkers): Clear cpu memory spaces because CPU previously would
  // accept inputs on any memory space. If this is fixed at some point, remove
  // this.
  if (IsCpuId(platform_id())) {
    dispatch_info.parameter_memory_space_kind_ids.clear();
  }
  auto loaded_executable = std::make_unique<CommonPjRtLoadedExecutable>(
      this, raw_client()->ToAsyncExecutable(std::move(executable)),
      std::move(dispatch_info), std::move(load_state));
  return std::unique_ptr<PjRtLoadedExecutable>(std::move(loaded_executable));
}

absl::StatusOr<PjRtDeviceEventRef> CommonPjRtClient::LinearizeHostBufferInto(
    const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
    std::optional<absl::Span<int64_t const>> byte_strides,
    HostBufferSemantics host_buffer_semantics,
    absl::AnyInvocable<void() &&> on_done_with_host_buffer,
    const xla::Shape& device_shape, PjRtRawBufferRef raw_buffer) {
  if (device_shape.IsToken()) {
    if (on_done_with_host_buffer) {
      std::move(on_done_with_host_buffer)();
    }
    return raw_buffer->MakeAllocationReadyEvent();
  }
  absl::InlinedVector<uint32_t, 4> dynamic_sizes;
  if (RequiresRuntimeShapeMetadata(device_shape, raw_buffer->memory_space())) {
    dynamic_sizes = {dims.begin(), dims.end()};
  }
  return LinearizeIntoImpl(data, type, dims, byte_strides,
                           host_buffer_semantics,
                           std::move(on_done_with_host_buffer), device_shape,
                           dynamic_sizes, raw_buffer);
}

absl::StatusOr<PjRtDeviceEventRef> CommonPjRtClient::LinearizeInto(
    const LiteralSlice& literal, const xla::Shape& device_shape,
    HostBufferSemantics host_buffer_semantics, PjRtRawBufferRef raw_buffer) {
  if (device_shape.IsToken()) {
    return raw_buffer->MakeAllocationReadyEvent();
  }
  absl::InlinedVector<int64_t, 4> strides(literal.shape().dimensions().size());
  ABSL_RETURN_IF_ERROR(
      ShapeUtil::ByteStrides(literal.shape(), absl::MakeSpan(strides)));
  absl::InlinedVector<uint32_t, 4> dynamic_sizes;
  if (RequiresRuntimeShapeMetadata(device_shape, raw_buffer->memory_space())) {
    dynamic_sizes.reserve(literal.shape().dimensions().size());
    for (int i = 0; i < literal.shape().dimensions().size(); ++i) {
      dynamic_sizes.push_back(literal.GetDynamicSize(i));
    }
  }
  return LinearizeIntoImpl(literal.untyped_data(), device_shape.element_type(),
                           device_shape.dimensions(), strides,
                           host_buffer_semantics,
                           /*on_done_with_host_buffer=*/nullptr, device_shape,
                           dynamic_sizes, raw_buffer);
}

bool CommonPjRtClient::ShouldPerformZeroCopyLinearize(
    const void* data, const xla::Shape& device_shape, PrimitiveType type,
    absl::Span<int64_t const> dims,
    std::optional<absl::Span<int64_t const>> byte_strides,
    PjRtMemorySpace* memory_space) {
  if (!device_shape.layout().tiles().empty()) {
    if (dims.size() != 1 || primitive_util::ByteWidth(type) != 4) {
      return false;
    }
  }
  const bool is_swap = IsSwapMemorySpace(memory_space);
  if (!is_swap && (absl::bit_cast<std::uintptr_t>(data) &
                   (raw_client()->GetDmaHostAlignment() - 1)) != 0) {
    return false;
  }
  Shape on_host_shape = ShapeUtil::MakeShape(type, dims);
  absl::InlinedVector<int64_t, 4> tmp_strides;
  if (!byte_strides) {
    tmp_strides.resize(dims.size());
    if (!ShapeUtil::UnpackedByteStrides(on_host_shape,
                                        absl::MakeSpan(tmp_strides))
             .ok()) {
      return false;
    }
    byte_strides = tmp_strides;
  }
  int64_t size = ShapeUtil::ByteSizeOf(on_host_shape);
  absl::StatusOr<int64_t> dma_size = GetDmaByteCount(device_shape);
  if (!dma_size.ok()) {
    return false;
  }
  absl::InlinedVector<int64_t, 4> shape_strides(
      device_shape.dimensions().size());
  if (!ShapeUtil::UnpackedByteStrides(device_shape,
                                      absl::MakeSpan(shape_strides))
           .ok()) {
    return false;
  }
  bool host_and_device_strides_equal =
      (size == 0 || *byte_strides == shape_strides);

  // Allocating multi-gigabyte pinned buffers can be very slow. In that case,
  // using a staging buffer is probably worse than not using one.
  // TODO(phawkins): add chunking for transfers.
  bool should_stage_transfers =
      !is_swap && should_stage_host_to_device_transfers() &&
      (!IsGpuId(platform_id()) || size < (int64_t{1} << 30)) &&
      !raw_client()->IsDmaMapped(data, size);

  return host_and_device_strides_equal && (*dma_size == size) &&
         !should_stage_transfers;
}

absl::StatusOr<PjRtDeviceEventRef> CommonPjRtClient::LinearizeIntoImpl(
    const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
    std::optional<absl::Span<int64_t const>> byte_strides,
    HostBufferSemantics host_buffer_semantics,
    absl::AnyInvocable<void() &&> on_done_with_host_buffer,
    const xla::Shape& device_shape, absl::Span<const uint32_t> dynamic_sizes,
    PjRtRawBufferRef raw_buffer) {
  auto* memory_space = raw_buffer->memory_space();
  tsl::profiler::TraceMeProducer producer("CommonPjRtClient::LinearizeIntoImpl",
                                          tsl::profiler::ContextType::kPjRt);

  tsl::AsyncValueRef<PjRtStagingBuffer> linearized;
  const bool zero_copy =
      raw_buffer->GetHostPointer() == nullptr &&
      host_buffer_semantics != HostBufferSemantics::kImmutableOnlyDuringCall &&
      dynamic_sizes.empty() &&
      ShouldPerformZeroCopyLinearize(data, device_shape, type, dims,
                                     byte_strides, memory_space);
  std::shared_ptr<TransposePlan> chunked_plan;
  std::optional<Shape> shrunk_shape;
  const bool is_prefix_kind = GetDynamicShapeKind(memory_space->kind_id()) ==
                              PjRtDynamicShapeKind::kPrefix;
  if (!zero_copy && (dynamic_sizes.empty() || is_prefix_kind) &&
      !GetInPlaceHostSpan(raw_buffer, raw_buffer->GetOnDeviceSizeInBytes())
           .has_value()) {
    if (is_prefix_kind) {
      ABSL_RETURN_IF_ERROR(ValidateDynamicSizes(
          device_shape, dynamic_sizes,
          device_shape.layout().dynamic_shape_metadata_prefix_bytes()));
    }
    ABSL_ASSIGN_OR_RETURN(shrunk_shape,
                     ResolveRuntimeDeviceShape(*this, device_shape,
                                               dynamic_sizes, memory_space));
    const Shape& runtime_shape = shrunk_shape ? *shrunk_shape : device_shape;
    chunked_plan = CreateChunkedTransposePlan(
        /*is_h2d=*/true, ShapeUtil::MakeShape(type, runtime_shape.dimensions()),
        byte_strides, runtime_shape);
  }
  if (zero_copy) {
    linearized = CreateStagingForZeroCopyLinearize(
        data, device_shape, memory_space, std::move(on_done_with_host_buffer));
  } else if (chunked_plan != nullptr) {
    PjRtDeviceEventPromiseRef copy_event_promise;
    PjRtDeviceEventRef copy_event;
    ABSL_ASSIGN_OR_RETURN(
        std::tie(copy_event_promise, copy_event),
        CreateLinkedEventPromise(memory_space, "BufferFromHostBuffer"));
    const bool sync =
        host_buffer_semantics == HostBufferSemantics::kImmutableOnlyDuringCall;
    auto host_read_done = tsl::MakeUnconstructedAsyncValueRef<bool>();
    RunPipelinedChunkedTransfer(
        this, std::move(chunked_plan),
        // TODO(phawkins): Pass `shrunk_shape` instead of the bounded
        // `device_shape` once TPU dynamic programs don't read unwritten memory
        // past the shrunk runtime extent.
        device_shape, raw_buffer, data, sync, producer.GetContextId(),
        std::move(copy_event_promise),
        [host_read_done = host_read_done.CopyRef(),
         on_done = std::move(on_done_with_host_buffer)](
            const absl::Status& status) mutable {
          if (on_done) {
            std::move(on_done)();
          }
          status.ok() ? host_read_done.emplace(true)
                      : host_read_done.SetError(status);
        },
        dynamic_sizes);
    if (sync) {
      tsl::BlockUntilReady(host_read_done.GetAsyncValue());
      if (const absl::Status* err = host_read_done.GetErrorIfPresent()) {
        return *err;
      }
    }
    return copy_event;
  } else {
    ABSL_ASSIGN_OR_RETURN(
        LinearizeThrottler::StagingReservation reservation,
        AllocateLinearizeDest(
            /*sync=*/host_buffer_semantics ==
                HostBufferSemantics::kImmutableOnlyDuringCall,
            // TODO(phawkins): Pass `shrunk_shape` instead of the bounded
            // `device_shape` once TPU dynamic programs don't read unwritten
            // memory past the shrunk runtime extent.
            device_shape, byte_strides.value_or(absl::Span<const int64_t>()),
            raw_buffer));
    // Linearize tiny transfers inline in the caller when staging credit is
    // immediately available, avoiding thread-pool handoff overhead.
    constexpr int64_t kMaxInlineLinearizeBytes = 64 * 1024;
    // TODO(parkers): IsCpuId because the linearization pool shares with the
    // execute pool on cpu, so we have potential deadlocks.
    if (host_buffer_semantics ==
            HostBufferSemantics::kImmutableOnlyDuringCall ||
        IsCpuId(platform_id()) ||
        memory_space->kind_id() == UnpinnedHostMemorySpace::kKindId ||
        (reservation.IsAvailable() &&
         raw_buffer->GetOnDeviceSizeInBytes() <= kMaxInlineLinearizeBytes)) {
      if (!reservation.IsAvailable()) {
        tsl::BlockUntilReady(reservation.GetAsyncValue());
      }
      ABSL_ASSIGN_OR_RETURN(linearized, std::move(reservation).Allocate());
      {
        tsl::port::ScopedDontFlushDenormal dont_flush;
        ABSL_RETURN_IF_ERROR(
            Linearize(linearized->data(), data,
                      byte_strides.value_or(absl::Span<const int64_t>()),
                      device_shape, dynamic_sizes, memory_space));
      }
      if (on_done_with_host_buffer) {
        std::move(on_done_with_host_buffer)();
        on_done_with_host_buffer = nullptr;
      }
    } else {
      PjRtDeviceEventPromiseRef copy_event_promise;
      PjRtDeviceEventRef copy_event;
      ABSL_ASSIGN_OR_RETURN(
          std::tie(copy_event_promise, copy_event),
          CreateLinkedEventPromise(memory_space, "BufferFromHostBuffer"));

      // Evaluate the dependency before the call: C++ argument evaluation
      // order is unspecified, and when the lambda argument (which moves
      // `reservation`) is evaluated before the dependency-list argument,
      // `reservation.CopyRCRef()` inline in the argument list would produce a
      // null reference and crash in RunWhenReady.
      tsl::RCReference<tsl::AsyncValue> reservation_dep =
          reservation.CopyRCRef();
      AsyncWorkRunner* runner = GetLinearizeWorkRunner(memory_space);
      runner->ExecuteWhenReady(
          {std::move(reservation_dep)},
          [this, reservation = std::move(reservation), copy_event_promise,
           raw_buffer = std::move(raw_buffer), data,
           byte_strides = byte_strides.has_value()
                              ? absl::InlinedVector<int64_t, 4>(
                                    byte_strides->begin(), byte_strides->end())
                              : absl::InlinedVector<int64_t, 4>(),
           dynamic_sizes = absl::InlinedVector<uint32_t, 4>(
               dynamic_sizes.begin(), dynamic_sizes.end()),
           device_shape, memory_space, context_id{producer.GetContextId()},
           on_done_with_host_buffer =
               std::move(on_done_with_host_buffer)]() mutable {
            tsl::profiler::TraceMeConsumer consumer(
                "H2D Dispatch", tsl::profiler::ContextType::kPjRt, context_id);
            tsl::AsyncValueRef<PjRtStagingBuffer> linearized;
            absl::Span<uint8_t> staging_data;
            absl::Status status = [&]() -> absl::Status {
              ABSL_ASSIGN_OR_RETURN(linearized, std::move(reservation).Allocate());
              staging_data = linearized->data();
              return Linearize(staging_data, data, byte_strides, device_shape,
                               dynamic_sizes, memory_space);
            }();
            if (on_done_with_host_buffer) {
              std::move(on_done_with_host_buffer)();
              on_done_with_host_buffer = nullptr;
            }
            if (!status.ok()) {
              linearized.reset();
              copy_event_promise.SetError(std::move(status));
              return;
            }
            PjRtDeviceEventRef copy_event;
            if (IsInPlaceLinearizeDest(raw_buffer, staging_data)) {
              linearized.reset();
              copy_event_promise.SetReady();
              return;
            }
            auto event = raw_buffer->CopyRawHostToDeviceAndReturnEvent(
                staging_data.data(), 0, staging_data.size());
            if (!event.ok()) {
              linearized.reset();
              copy_event_promise.SetError(event.status());
              return;
            }
            event->ptr().DeleteWhenReady(
                tsl::RCReference<tsl::AsyncValue>(std::move(linearized)));
            copy_event_promise.Set(event.value());
          });
      return copy_event;
    }
  }

  if (!linearized.IsAvailable()) {
    tsl::BlockUntilReady(linearized.GetAsyncValue());
  }
  if (auto* error = linearized.GetAsyncValue()->GetErrorIfPresent()) {
    return *error;
  }
  auto staging_data = linearized->const_data();
  if (IsInPlaceLinearizeDest(raw_buffer, staging_data)) {
    PjRtDeviceEventPromiseRef copy_event_promise;
    PjRtDeviceEventRef copy_event;
    ABSL_ASSIGN_OR_RETURN(
        std::tie(copy_event_promise, copy_event),
        CreateLinkedEventPromise(memory_space, "BufferFromHostBuffer"));
    copy_event_promise.SetReady();
    return copy_event;
  }
  auto event = raw_buffer->CopyRawHostToDeviceAndReturnEvent(
      staging_data.data(), 0, staging_data.size());
  if (!event.ok()) {
    PjRtDeviceEventPromiseRef copy_event_promise;
    PjRtDeviceEventRef copy_event;
    ABSL_ASSIGN_OR_RETURN(
        std::tie(copy_event_promise, copy_event),
        CreateLinkedEventPromise(memory_space, "BufferFromHostBuffer"));
    copy_event_promise.SetError(event.status());
    return copy_event;
  }
  event->ptr().DeleteWhenReady(
      tsl::RCReference<tsl::AsyncValue>(std::move(linearized)));
  return event.value();
}

bool CommonPjRtClient::ShouldDoDirectTransfer(
    const MutableLiteralBase& literal, const Shape& shape,
    PjRtMemorySpace* memory_space) const {
  if (shape.IsTuple()) {
    return false;
  }
  if (!IsGpuId(platform_id()) && should_stage_host_to_device_transfers() &&
      !IsSwapMemorySpace(memory_space) &&
      !raw_client()->IsDmaMapped(literal.untyped_data(),
                                 literal.size_bytes())) {
    return false;
  }
  if (primitive_util::IsSubByteNonPredType(shape.element_type())) {
    return false;
  }
  if (!shape.layout().tiles().empty()) {
    if (primitive_util::ByteWidth(shape.element_type()) > 4) {
      return false;
    }
    if (shape.layout().tiles()[0].dimensions() !=
        absl::Span<const int64_t>({1})) {
      return false;
    }
  }
  auto kind = GetDynamicShapeKind(memory_space->kind_id());
  auto requirements =
      PjRtShapeAndMetadataTransferRequirements::Get(shape, kind);
  if (requirements.size != ShapeUtil::ByteSizeOf(shape)) {
    return false;
  }
  if (literal.shape().has_layout()) {
    return Layout::Equal()
        .IgnoreTiles()
        .IgnoreTailPaddingAlignmentInElements()
        .IgnoreMemorySpace()(shape.layout(), literal.shape().layout());
  }
  return Layout::Equal()
      .IgnoreTiles()
      .IgnoreTailPaddingAlignmentInElements()
      .IgnoreMemorySpace()(shape.layout(), LayoutUtil::MakeDescendingLayout(
                                               shape.dimensions().size()));
}

absl::Status CommonPjRtClient::Delinearize(absl::Span<const uint8_t> input_data,
                                           const Shape& shape,
                                           MutableLiteralBase* literal,
                                           PjRtMemorySpace* memory_space) {
  if (tiled_linearizer_options_.has_value() && IsTpuId(platform_id()) &&
      (memory_space == nullptr ||
       memory_space->kind_id() != UnpinnedHostMemorySpace::kKindId)) {
    tsl::profiler::TraceMe traceme([&] {
      return tsl::profiler::TraceMeEncode(
          "CommonPjRtClient::Delinearize",
          {{"shape", shape.ToString(/*print_layout=*/true)}});
    });
    ABSL_RETURN_IF_ERROR(TiledLinearizer::Delinearize(literal->shape(), input_data,
                                                 shape.layout(), literal,
                                                 *tiled_linearizer_options_));
    raw_client()->RecordLinearizeBytes(/*is_h2d=*/false, input_data.size());
    return absl::OkStatus();
  }

  xla::Layout literal_layout;
  bool need_transpose = false;
  if (shape.IsArray()) {
    if (literal->shape().has_layout()) {
      literal_layout = literal->shape().layout();
    } else {
      literal_layout =
          LayoutUtil::MakeDescendingLayout(shape.dimensions().size());
    }
    // Literals always strip `element_size_in_bits` to 0 (storing sub-byte
    // elements unpacked, 1 byte per element) and use default `memory_space`,
    // whereas PJRT buffer shapes carry packed `element_size_in_bits` and the
    // buffer's memory space. Ignore both when checking whether the layout
    // requires a transpose.
    need_transpose = !Layout::Equal().IgnoreElementSize().IgnoreMemorySpace()(
        literal_layout, shape.layout());
  }

  absl::Span<const char> input_span{
      reinterpret_cast<const char*>(input_data.data()), input_data.size()};
  size_t output_size =
      static_cast<size_t>(ShapeUtil::ByteSizeOf(literal->shape()));
  absl::Span<char> output_span{static_cast<char*>(literal->untyped_data()),
                               output_size};

  if (need_transpose) {
    std::vector<char> staged_buffer;
    if (primitive_util::IsSubByteNonPredType(shape.element_type())) {
      staged_buffer.resize(output_size);
      primitive_util::UnpackIntN(shape.element_type(), input_span,
                                 absl::MakeSpan(staged_buffer));
      input_span = absl::MakeConstSpan(staged_buffer);
    }

    absl::InlinedVector<int64_t, 4> byte_strides(shape.dimensions().size());
    ABSL_RETURN_IF_ERROR(
        ShapeUtil::UnpackedByteStrides(shape, absl::MakeSpan(byte_strides)));
    absl::Span<const int64_t> dims = shape.dimensions();
    absl::InlinedVector<int64_t, 4> permutation(dims.size());
    absl::c_reverse_copy(literal_layout.minor_to_major(), permutation.begin());
    TransposePlan::Options options;
    options.elem_size_in_bytes =
        primitive_util::ByteWidth(shape.element_type());
    options.dims = dims;
    options.permutation = permutation;
    options.input_striding = TransposePlan::Striding{byte_strides};
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<TransposePlan> plan,
                     GetTransposePlan(options));
    plan->Execute(input_span.data(), output_span.data());
  } else {
    if (primitive_util::IsSubByteNonPredType(shape.element_type())) {
      primitive_util::UnpackIntN(shape.element_type(), input_span, output_span);
    } else if (output_size > 0) {
      std::memcpy(output_span.data(), input_span.data(), output_size);
    }
  }

  return absl::OkStatus();
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> CommonPjRtClient::DefineBuffer(
    std::shared_ptr<const Shape> on_device_shape, PjRtMemorySpace* memory_space,
    PjRtRawBufferRef raw_buffer,
    absl::InlinedVector<PjRtDeviceEventRef, 2> definition_device_events) {
  if (on_device_shape->IsTuple()) {
    return absl::InvalidArgumentError(
        "DefineBuffer: Can't define a tuple buffer.");
  }
  if (raw_buffer && raw_buffer->memory_space() != memory_space) {
    return absl::InvalidArgumentError(
        absl::StrFormat("DefineBuffer: Mismatch in memory spaces: %s vs %s",
                        raw_buffer->memory_space()->DebugString(),
                        memory_space->DebugString()));
  }
  return std::make_unique<CommonPjRtBufferImpl>(
      std::move(on_device_shape),
      std::make_unique<AbstractTrackedDeviceBuffer>(
          std::move(raw_buffer), std::move(definition_device_events),
          use_stream_based_compaction()),
      memory_space);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> CommonPjRtClient::CreateErrorBuffer(
    absl::Status error, const Shape& shape, PjRtMemorySpace* memory,
    const Layout* layout) {
  if (shape.IsTuple()) {
    return InvalidArgument(
        "Tuples are not supported in CommonPjRtClient::CreateErrorBuffer");
  }
  if (memory->client() != this) {
    return absl::InvalidArgumentError(
        "Memory space is not attached to this client");
  }
  auto* device = memory->devices()[0];
  VLOG(1) << "CommonPjRtBufferImpl::CreateErrorBuffer: shape: "
          << shape.ToString() << " device: " << device->DebugString()
          << " layout: " << (layout != nullptr ? layout->ToString() : "nullptr")
          << " error: " << error;

  ABSL_ASSIGN_OR_RETURN(Shape device_shape,
                   MakeDefaultShapeForMemorySpace(memory, shape, layout));

  ABSL_ASSIGN_OR_RETURN(auto definition_event,
                   CreateDeviceEvent(memory, tsl::Future<>(std::move(error))));

  PjRtRawBufferRef raw_buffer;
  if (!SupportsPredeterminedError(memory)) {
    ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                     GetOnDeviceBytesCount(memory, device_shape));
    ABSL_ASSIGN_OR_RETURN(raw_buffer,
                     AllocateRawBuffer(memory, on_device_bytes_count,
                                       /*retry_on_oom=*/true,
                                       /*allocate_after=*/{}));
  }

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  definition_events.emplace_back(std::move(definition_event));
  return DefineBuffer(std::make_shared<const Shape>(std::move(device_shape)),
                      memory, std::move(raw_buffer),
                      std::move(definition_events));
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> CommonPjRtClient::MakeUndonatable(
    std::unique_ptr<PjRtBuffer> buffer) {
  if (!buffer) {
    return absl::InvalidArgumentError("buffer cannot be null");
  }
  auto* common_pjrt_buffer = dynamic_cast<CommonPjRtBuffer*>(buffer.get());
  if (!common_pjrt_buffer) {
    return absl::InvalidArgumentError(
        "MakeUndonatable requires a buffer backed by CommonPjRtBuffer");
  }
  std::shared_ptr<const Shape> on_device_shape =
      std::make_shared<const Shape>(common_pjrt_buffer->on_device_shape());
  PjRtMemorySpace* memory_space = common_pjrt_buffer->memory_space();
  if (IsSwapMemorySpace(memory_space)) {
    return absl::UnimplementedError(
        "MakeUndonatable is not supported for swap memory space.");
  }

  ABSL_ASSIGN_OR_RETURN(auto tracked_buffer,
                   common_pjrt_buffer->DonateTrackedBuffer());

  PjRtRawBufferRef raw_buffer = tracked_buffer->raw_buffer();
  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events(
      tracked_buffer->definition_events().begin(),
      tracked_buffer->definition_events().end());

  // Defer raw buffer reclamation until in-flight definition and usage events
  // finish.
  tracked_buffer.release()->Delete(memory_space);

  return std::make_unique<UndonatableCommonPjRtBuffer>(
      std::move(on_device_shape), std::move(raw_buffer),
      std::move(definition_events), memory_space);
}

Future<> CommonPjRtClient::CreateProfiledFuture(PjRtMemorySpace* memory_space,
                                                const char* callee_type,
                                                const char* callee_method,
                                                Future<> future) {
  if (!event_tracker()) {
    return FutureHelpers::WithProfiling(
        std::move(future),
        /*on_block_start=*/
        [callee_type, callee_method] {
          tsl::profiler::TraceMeProducer traceme(
              [&] { return absl::StrCat(callee_type, "::", callee_method); });
          VLOG(1) << callee_type << "::" << callee_method;
          FutureHelpers::ProfilingKeys keys;
          keys.traceme_context_id = traceme.GetContextId();
          return keys;
        },
        /*on_block_end=*/
        [callee_type, callee_method](FutureHelpers::ProfilingKeys keys) {
          tsl::profiler::TraceMeConsumer traceme(
              [&] { return absl::StrCat(callee_type, "::", callee_method); },
              keys.traceme_context_id);
        });
  }
  auto* ready_event = future.async_value();
  return FutureHelpers::WithProfiling(
      std::move(future),
      /*on_block_start=*/
      [this, memory_space, ready_event = FormRef(ready_event), callee_type,
       callee_method] {
        tsl::profiler::TraceMeProducer traceme(
            [&] { return absl::StrCat(callee_type, "::", callee_method); });
        VLOG(1) << callee_type << "::" << callee_method;
        if (event_tracker()) {
          event_tracker()->RegisterClientThreadWait(
              memory_space->ToCApiPtr(), std::move(ready_event),
              absl::StrCat(callee_type, "::", callee_method));
        }
        FutureHelpers::ProfilingKeys keys;
        keys.traceme_context_id = traceme.GetContextId();
        return keys;
      },
      /*on_block_end=*/
      [callee_type, callee_method](FutureHelpers::ProfilingKeys keys) {
        tsl::profiler::TraceMeConsumer traceme(
            [&] { return absl::StrCat(callee_type, "::", callee_method); },
            keys.traceme_context_id);
      });
}

std::pair<Promise<>, Future<>> CommonPjRtClient::CreateLinkedUserPromise(
    PjRtMemorySpace* memory_space, const char* callee_type,
    const char* callee_method, absl::string_view debug_info) {
  auto [promise, future] = MakePromise<>();
  auto profiled_future = CreateProfiledFuture(memory_space, callee_type,
                                              callee_method, std::move(future));
  TrackFuture(memory_space, debug_info, profiled_future);
  return std::make_pair(std::move(promise), std::move(profiled_future));
}

absl::StatusOr<xla::Shape> CommonPjRtClient::GetCopyDestinationShape(
    const xla::Shape& shape, PjRtMemorySpace* src_memory_space,
    PjRtMemorySpace* dst_memory_space) {
  auto other_client =
      dynamic_cast<CommonPjRtClient*>(dst_memory_space->client());
  if (!other_client) {
    return absl::InternalError(absl::StrFormat(
        "GetCopyDestinationShape not supported %s -> %s",
        src_memory_space->ToString(), dst_memory_space->ToString()));
  }
  if (shape.IsToken()) {
    return shape;
  }
  if (this == dst_memory_space->client()) {
    if (IsCpuId(platform_id()) ||
        (src_memory_space->kind_id() == UnpinnedHostMemorySpace::kKindId) ==
            (dst_memory_space->kind_id() == UnpinnedHostMemorySpace::kKindId)) {
      return MakeDefaultShapeForMemorySpace(
          dst_memory_space, shape,
          shape.has_layout() ? &shape.layout() : nullptr);
    }
  }
  return other_client->MakeDefaultShapeForMemorySpace(
      dst_memory_space,
      xla::ShapeUtil::MakeShapeWithDescendingLayout(shape.element_type(),
                                                    shape.dimensions()),
      /*layout=*/nullptr);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtClient::BufferFromHostLiteral(const LiteralSlice& literal,
                                        PjRtMemorySpace* memory_space,
                                        const Layout* device_layout) {
  const Shape& shape = literal.shape();

  if (shape.IsTuple()) {
    return InvalidArgument(
        "Tuples are not supported in CommonPjRtClient::BufferFromHostLiteral");
  }
  tsl::profiler::TraceMeProducer producer(
      "CommonPjRtClient::BufferFromHostLiteral",
      tsl::profiler::ContextType::kPjRt);
  ABSL_ASSIGN_OR_RETURN(Shape device_shape, MakeDefaultShapeForMemorySpace(
                                           memory_space, shape, device_layout));
  ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                   GetOnDeviceBytesCount(memory_space, device_shape));
  ABSL_ASSIGN_OR_RETURN(auto raw_buffer,
                   AllocateRawBuffer(memory_space, on_device_bytes_count,
                                     /*retry_on_oom=*/true,
                                     /*allocate_after=*/{}));
  ABSL_ASSIGN_OR_RETURN(
      auto definition_event,
      LinearizeInto(literal, device_shape,
                    HostBufferSemantics::kImmutableUntilTransferCompletes,
                    raw_buffer));
  return DefineBuffer(std::move(device_shape), memory_space,
                      std::move(raw_buffer), {std::move(definition_event)});
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtClient::CreateUninitializedBuffer(const Shape& shape,
                                            PjRtMemorySpace* memory_space) {
  if (shape.IsTuple()) {
    return InvalidArgument(
        "Tuples are not supported in "
        "CommonPjRtClient::CreateUninitializedBuffer");
  }
  Shape device_shape;
  if (!primitive_util::IsArrayType(shape.element_type())) {
    device_shape = shape;
  } else {
    if (shape.has_layout()) {
      ABSL_ASSIGN_OR_RETURN(device_shape, MakeDefaultShapeForMemorySpace(
                                         memory_space, shape, &shape.layout()));
    } else {
      ABSL_ASSIGN_OR_RETURN(device_shape, MakeDefaultShapeForMemorySpace(
                                         memory_space, shape, nullptr));
    }
  }
  ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                   GetOnDeviceBytesCount(memory_space, device_shape));
  ABSL_ASSIGN_OR_RETURN(auto raw_buffer,
                   AllocateRawBuffer(memory_space, on_device_bytes_count,
                                     /*retry_on_oom=*/true,
                                     /*allocate_after=*/{}));
  ABSL_ASSIGN_OR_RETURN(auto definition_event,
                   raw_buffer->MakeAllocationReadyEvent());
  ABSL_ASSIGN_OR_RETURN(auto output_buffer,
                   DefineBuffer(std::move(device_shape), memory_space,
                                raw_buffer, {std::move(definition_event)}));
  return output_buffer;
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtClient::CreateBufferFromExternalWrite(
    const Shape& shape, PjRtMemorySpace* memory_space,
    absl::FunctionRef<Future<>(PjRtRawBufferRef raw)> cb,
    const Layout* device_layout) {
  if (!shape.IsArray()) {
    return InvalidArgument(
        "CommonPjRtClient::CreateBufferFromExternalWrite only supports array "
        "shapes: %s",
        shape.ToString());
  }
  if (memory_space == nullptr || memory_space->client() != this) {
    return InvalidArgument(
        "CreateBufferFromExternalWrite requires a memory space attached to "
        "this client");
  }
  ABSL_ASSIGN_OR_RETURN(Shape device_shape, MakeDefaultShapeForMemorySpace(
                                           memory_space, shape, device_layout));
  if (RequiresRuntimeShapeMetadata(device_shape, memory_space)) {
    return InvalidArgument(
        "Dynamic shapes with runtime metadata are not supported in "
        "CommonPjRtClient::CreateBufferFromExternalWrite: %s",
        device_shape.ToString());
  }
  ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                   GetOnDeviceBytesCount(memory_space, device_shape));
  ABSL_ASSIGN_OR_RETURN(PjRtRawBufferRef raw_buffer,
                   AllocateRawBuffer(memory_space, on_device_bytes_count,
                                     /*retry_on_oom=*/true,
                                     /*allocate_after=*/{}));
  ABSL_ASSIGN_OR_RETURN(PjRtDeviceEventRef allocation_event,
                   raw_buffer->MakeAllocationReadyEvent());
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventRef definition_event;
  ABSL_ASSIGN_OR_RETURN(
      std::tie(definition_event_promise, definition_event),
      CreateLinkedEventPromise(memory_space, "CreateBufferFromExternalWrite"));
  if (event_tracking_enabled()) {
    AddEventDependencies(memory_space, definition_event_promise.event(),
                         absl::MakeConstSpan(&allocation_event, 1));
  }
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtBuffer> output_buffer,
                   DefineBuffer(std::move(device_shape), memory_space,
                                raw_buffer, {std::move(definition_event)}));

  Future<> write_done = cb(raw_buffer);
  // Keep the memory alive until the external write has finished, even if the
  // returned buffer is deleted first. Drop the extra reference before resolving
  // the promise: an inline waiter may delete the buffer and reuse its memory.
  write_done.OnReady(
      [raw_buffer = std::move(raw_buffer),
       allocation_event = std::move(allocation_event),
       definition_event_promise =
           std::move(definition_event_promise)](absl::Status status) mutable {
        raw_buffer.reset();
        if (!status.ok()) {
          definition_event_promise.SetError(std::move(status));
          return;
        }
        PjRtDeviceEventPtr alloc_ptr = allocation_event.ptr();
        alloc_ptr.AndThen([allocation_event = std::move(allocation_event),
                           definition_event_promise =
                               std::move(definition_event_promise)]() mutable {
          if (std::optional<absl::Status> error =
                  allocation_event.GetErrorIfPresent()) {
            definition_event_promise.SetError(*std::move(error));
          } else {
            definition_event_promise.SetReady();
          }
        });
      });
  return output_buffer;
}

absl::StatusOr<
    std::pair<std::unique_ptr<PjRtBuffer>, PjRtFulfillAliasBufferCallback>>
CommonPjRtClient::CreateAliasBuffer(const Shape& shape,
                                    PjRtMemorySpace* memory_space) {
  PjRtRawBufferRef raw_buffer;
  PjRtFulfillAliasRawBufferCallbackRef buffer_promise;

  auto shared_shape = std::make_shared<const Shape>(shape);
  ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                   GetOnDeviceBytesCount(memory_space, *shared_shape));

  ABSL_ASSIGN_OR_RETURN(std::tie(raw_buffer, buffer_promise),
                   CreateRawBufferChannel(memory_space, on_device_bytes_count));

  xla::PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventRef definition_event;
  ABSL_ASSIGN_OR_RETURN(
      std::tie(definition_event_promise, definition_event),
      CreateLinkedEventPromise(memory_space, "CreateRawBufferChannel"));

  PjRtFulfillAliasBufferCallback fulfill_cb =
      [buffer_promise = std::move(buffer_promise),
       definition_event_promise = std::move(definition_event_promise),
       memory_space,
       shared_shape](absl::StatusOr<xla::PjRtBuffer*> buffer_or) mutable {
        if (!buffer_or.ok()) {
          definition_event_promise.SetError(buffer_or.status());
          PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
              std::move(buffer_promise), buffer_or.status());
          return buffer_or.status();
        }
        xla::PjRtBuffer* buffer = buffer_or.value();
        if (buffer->on_device_shape() != *shared_shape) {
          auto status = absl::InvalidArgumentError(absl::StrFormat(
              "Shape mismatch in CreateRawBufferChannel fulfill: expected %s, "
              "got %s",
              shared_shape->ToString(), buffer->on_device_shape().ToString()));
          definition_event_promise.SetError(status);
          PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
              std::move(buffer_promise), status);
          return status;
        }
        xla::CommonPjRtBuffer* common_buffer =
            dynamic_cast<xla::CommonPjRtBuffer*>(buffer);
        if (common_buffer == nullptr) {
          auto status =
              absl::InternalError("Failed to cast to CommonPjRtBuffer");
          definition_event_promise.SetError(status);
          PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
              std::move(buffer_promise), status);
          return status;
        }
        xla::CommonPjRtBuffer::ScopedHold hold =
            common_buffer->GetBufferWithHold(
                xla::CommonPjRtBuffer::ScopedHold::kDonation);
        if (!hold.ok()) {
          absl::Status status = hold.status();
          definition_event_promise.SetError(status);
          PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
              std::move(buffer_promise), status);
          return status;
        }
        auto device_event_or = hold.buffer()->GetDefinitionEvent(memory_space);
        if (!device_event_or.ok()) {
          auto status = device_event_or.status();
          definition_event_promise.SetError(status);
          PjRtFulfillAliasRawBufferCallbackInterface::FulfillError(
              std::move(buffer_promise), status);
          return status;
        }
        auto status = PjRtFulfillAliasRawBufferCallbackInterface::FulfillBuffer(
            std::move(buffer_promise), hold.buffer()->raw_buffer());
        if (!status.ok()) {
          definition_event_promise.SetError(status);
          return status;
        }

        definition_event_promise.Set(std::move(*device_event_or));
        hold.ConfirmDonation();
        return absl::OkStatus();
      };

  ABSL_ASSIGN_OR_RETURN(
      auto result_buffer,
      DefineBuffer(shared_shape, memory_space, std::move(raw_buffer),
                   {std::move(definition_event)}));

  return std::make_pair(std::move(result_buffer), std::move(fulfill_cb));
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtClient::BufferFromHostBuffer(
    const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
    std::optional<absl::Span<int64_t const>> byte_strides,
    HostBufferSemantics host_buffer_semantics,
    absl::AnyInvocable<void() &&> on_done_with_host_buffer,
    PjRtMemorySpace* memory_space, const Layout* device_layout) {
  Shape shape;
  if (type == TOKEN) {
    shape = ShapeUtil::MakeTokenShape();
  } else {
    ABSL_ASSIGN_OR_RETURN(shape, ShapeUtil::MakeValidatedShape(type, dims));
  }
  ABSL_ASSIGN_OR_RETURN(Shape device_shape, MakeDefaultShapeForMemorySpace(
                                           memory_space, shape, device_layout));
  auto shared_device_shape =
      std::make_shared<const Shape>(std::move(device_shape));
  if (host_buffer_semantics ==
          PjRtClient::HostBufferSemantics::kImmutableZeroCopy ||
      host_buffer_semantics ==
          PjRtClient::HostBufferSemantics::kMutableZeroCopy) {
    if (BufferFromHostBufferSupportsZeroCopy(data, type, dims, byte_strides,
                                             *shared_device_shape, memory_space,
                                             device_layout)) {
      ABSL_ASSIGN_OR_RETURN(
          int64_t on_device_bytes_count,
          GetOnDeviceBytesCount(memory_space, *shared_device_shape));
      ABSL_ASSIGN_OR_RETURN(
          auto raw_buffer,
          ImportForeignMemory(
              const_cast<void*>(data),  // CONST_CAST_OK=flag controlled.
              std::move(on_done_with_host_buffer), on_device_bytes_count,
              memory_space,
              host_buffer_semantics ==
                  PjRtClient::HostBufferSemantics::kMutableZeroCopy));
      ABSL_ASSIGN_OR_RETURN(
          auto output_buffer,
          DefineBuffer(shared_device_shape, memory_space, raw_buffer,
                       absl::InlinedVector<PjRtDeviceEventRef, 2>{}));
      return output_buffer;
    }
  }

  ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                   GetOnDeviceBytesCount(memory_space, *shared_device_shape));
  ABSL_ASSIGN_OR_RETURN(auto raw_buffer,
                   AllocateRawBuffer(memory_space, on_device_bytes_count,
                                     /*retry_on_oom=*/true,
                                     /*allocate_after=*/{}));
  ABSL_ASSIGN_OR_RETURN(auto definition_event,
                   LinearizeHostBufferInto(data, type, dims, byte_strides,
                                           host_buffer_semantics,
                                           std::move(on_done_with_host_buffer),
                                           *shared_device_shape, raw_buffer));
  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtBuffer> output_buffer,
                   DefineBuffer(shared_device_shape, memory_space, raw_buffer,
                                {std::move(definition_event)}));
  return output_buffer;
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtClient::BufferFromHostBuffer(
    const void* data, PrimitiveType type, absl::Span<int64_t const> dims,
    std::optional<absl::Span<int64_t const>> byte_strides,
    HostBufferSemantics host_buffer_semantics,
    absl::AnyInvocable<void() &&> on_done_with_host_buffer,
    PjRtBuffer* donated_dst, const Layout* device_layout) {
  auto* common_donated_dst = dynamic_cast<CommonPjRtBuffer*>(donated_dst);
  PjRtMemorySpace* memory_space = donated_dst->memory_space();
  if (memory_space->client() != this) {
    return InvalidArgument("Invalid buffer passed to BufferFromHostBuffer: %s",
                           memory_space->DebugString());
  }
  ABSL_ASSIGN_OR_RETURN(const Shape shape,
                   ShapeUtil::MakeValidatedShape(type, dims));
  ABSL_ASSIGN_OR_RETURN(Shape device_shape, MakeDefaultShapeForMemorySpace(
                                           memory_space, shape, device_layout));
  auto shared_device_shape =
      std::make_shared<const Shape>(std::move(device_shape));
  if (host_buffer_semantics ==
          PjRtClient::HostBufferSemantics::kImmutableZeroCopy ||
      host_buffer_semantics ==
          PjRtClient::HostBufferSemantics::kMutableZeroCopy) {
    if (BufferFromHostBufferSupportsZeroCopy(data, type, dims, byte_strides,
                                             *shared_device_shape, memory_space,
                                             device_layout)) {
      return BufferFromHostBuffer(data, type, dims, byte_strides,
                                  host_buffer_semantics,
                                  std::move(on_done_with_host_buffer),
                                  donated_dst->memory_space(), device_layout);
    }
  }

  ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                   GetOnDeviceBytesCount(memory_space, *shared_device_shape));
  auto hold = common_donated_dst->GetBufferWithHold(
      CommonPjRtBuffer::ScopedHold::kDonation);
  if (!hold.ok()) {
    return InvalidArgument("Invalid buffer passed to BufferFromHostBuffer: %s",
                           hold.status().ToString());
  }
  auto raw_buffer = hold.buffer()->raw_buffer();
  if (raw_buffer->GetOnDeviceSizeInBytes() != on_device_bytes_count) {
    return InvalidArgument(
        "Invalid buffer passed to BufferFromHostBuffer: %d vs %d",
        raw_buffer->GetOnDeviceSizeInBytes(), on_device_bytes_count);
  }

  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventRef definition_event;
  ABSL_ASSIGN_OR_RETURN(
      std::tie(definition_event_promise, definition_event),
      CreateLinkedEventPromise(memory_space, "BufferFromHostBuffer"));
  absl::StatusOr<std::unique_ptr<PjRtBuffer>> output_buffer =
      DefineBuffer(shared_device_shape, memory_space, raw_buffer,
                   {std::move(definition_event)});
  if (!output_buffer.ok()) {
    definition_event_promise.SetError(output_buffer.status());
    return output_buffer.status();
  }
  auto events = hold.buffer()->GetAsyncValueDefinitionAndUsageDeviceEvents();
  hold.ConfirmDonation();

  xla::ExecuteWhenReady(
      events, async_work_runner(),
      [this, definition_event_promise = std::move(definition_event_promise),
       data, type, dims, byte_strides, host_buffer_semantics,
       on_done_with_host_buffer = std::move(on_done_with_host_buffer),
       raw_buffer, shared_device_shape]() mutable {
        auto definition_event = LinearizeHostBufferInto(
            data, type, dims, byte_strides, host_buffer_semantics,
            std::move(on_done_with_host_buffer), *shared_device_shape,
            raw_buffer);
        if (definition_event.ok()) {
          definition_event_promise.Set(*std::move(definition_event));
        } else {
          definition_event_promise.SetError(definition_event.status());
        }
      });
  return *std::move(output_buffer);
}

absl::StatusOr<int64_t> CommonPjRtClient::GetOnDeviceBytesCount(
    int memory_space_kind, const xla::Shape& shape) const {
  return PjRtGetOnDeviceBytesCount(shape,
                                   GetDynamicShapeKind(memory_space_kind));
}

absl::StatusOr<int64_t> CommonPjRtClient::GetDmaByteCount(
    const xla::Shape& shape) const {
  if (!shape.IsToken() && !shape.has_layout()) {
    return absl::FailedPreconditionError(
        "Buffer's on-device shape has no layout. Cannot determine on-device "
        "bytes count.");
  }
  auto requirements = PjRtShapeAndMetadataTransferRequirements::Get(shape);
  if (requirements.unpadded_size != requirements.size) {
    if (std::optional<size_t> alignment = raw_client()->GetDmaSizeAlignment()) {
      return RoundUpTo<int64_t>(requirements.unpadded_size, *alignment);
    }
  }
  return static_cast<int64_t>(requirements.size);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtClient::CreateViewOfDeviceBuffer(
    void* device_ptr, const Shape& shape, PjRtMemorySpace* memory_space,
    std::function<void()> on_delete_callback,
    std::optional<std::intptr_t> stream, bool is_mutable) {
  ABSL_ASSIGN_OR_RETURN(
      Shape device_shape,
      MakeDefaultShapeForMemorySpace(
          memory_space, shape, shape.has_layout() ? &shape.layout() : nullptr));
  ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                   GetOnDeviceBytesCount(memory_space, device_shape));
  absl::AnyInvocable<void() &&> delete_callback = nullptr;
  if (on_delete_callback != nullptr) {
    delete_callback = std::move(on_delete_callback);
  }
  ABSL_ASSIGN_OR_RETURN(
      auto raw_buffer,
      ImportForeignMemory(device_ptr, std::move(delete_callback),
                          on_device_bytes_count, memory_space, is_mutable));

  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  if (stream.has_value()) {
    ABSL_ASSIGN_OR_RETURN(
        PjRtDeviceEventRef stream_event,
        raw_client()->CreateDeviceEventForStream(
            memory_space->devices()[0]->local_device_id(), *stream));
    definition_events.emplace_back(std::move(stream_event));
  }

  ABSL_ASSIGN_OR_RETURN(auto output_buffer,
                   DefineBuffer(std::move(device_shape), memory_space,
                                raw_buffer, std::move(definition_events)));
  return output_buffer;
}

absl::StatusOr<xla::Shape> CommonPjRtClient::MakeDefaultShapeForMemorySpace(
    PjRtMemorySpace* memory_space, xla::Shape shape,
    const xla::Layout* layout) const {
  ABSL_ASSIGN_OR_RETURN(auto* topology, GetTopologyDescription());
  return topology->MakeCanonicalShapeForMemorySpace(memory_space->kind_id(),
                                                    std::move(shape), layout);
}
absl::StatusOr<Layout> CommonPjRtClient::GetDefaultLayout(
    PrimitiveType element_type, absl::Span<const int64_t> dims) {
  ABSL_ASSIGN_OR_RETURN(auto* topology, GetTopologyDescription());
  return topology->GetDefaultLayout(element_type, dims);
}

tsl::Future<> CommonPjRtClient::MakeTrackedReadyFuture(
    PjRtDeviceEventPtr device_event, PjRtMemorySpace* memory_space,
    const char* callee_type, const char* callee_method) {
  auto [promise, result] = CreateLinkedUserPromise(
      memory_space, callee_type, callee_method, callee_method);
  device_event.AndThen([promise = std::move(promise), device_event]() mutable {
    if (auto error = device_event.GetErrorIfPresent()) {
      promise.Set(*error);
    } else {
      promise.Set();
    }
  });
  return result;
}

absl::StatusOr<std::shared_ptr<TransposePlan>>
CommonPjRtClient::GetTransposePlan(const TransposePlan::Options& options) {
  absl::MutexLock lock(transpose_mu_);
  return transpose_cache_.GetOrCreate(options);
}

Future<> CommonPjRtRawBufferImpl::CopyRawHostToDevice(const void* src,
                                                      int64_t offset,
                                                      int64_t transfer_size) {
  auto event =
      CopyRawHostToDeviceAndReturnEvent(src, offset, transfer_size, {});
  if (!event.ok()) {
    return Future<>(event.status());
  }
  return absl::down_cast<CommonPjRtClient*>(memory_space()->client())
      ->MakeTrackedReadyFuture(event->ptr(), memory_space(),
                               "CommonPjRtRawBuffer", "CopyRawHostToDevice");
}

Future<> CommonPjRtRawBufferImpl::CopyRawDeviceToHost(void* dst, int64_t offset,
                                                      int64_t transfer_size) {
  auto event =
      CopyRawDeviceToHostAndReturnEvent(dst, offset, transfer_size, {});
  if (!event.ok()) {
    return Future<>(event.status());
  }
  return absl::down_cast<CommonPjRtClient*>(memory_space()->client())
      ->MakeTrackedReadyFuture(event->ptr(), memory_space(),
                               "CommonPjRtRawBuffer", "CopyRawDeviceToHost");
}

void CommonPjRtRawBufferImpl::ScheduleCopyTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtDeviceEventRefVector control_deps, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  if (auto* dst_swap = dst_raw_buffer->down_cast<SwapRawBuffer>();
      dst_swap != nullptr) {
    dst_swap->ScheduleCopyFrom(
        std::move(transfer_dependency_events), std::move(control_deps),
        tsl::FormRef(this), std::move(definition_event_promise),
        std::move(src_usage_event_promise), std::move(allocation_event));
    return;
  }
  PjRtDeviceEventSpan events_span(transfer_dependency_events);
  CommonPjRtClient* client =
      absl::down_cast<CommonPjRtClient*>(memory_space()->client());
  AsyncWorkRunner* async_work_runner = client->async_work_runner();

  ScopedLauncher launcher(
      [src_raw_buffer = tsl::FormRef(this),
       dst_raw_buffer = std::move(dst_raw_buffer),
       definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       allocation_event = std::move(allocation_event),
       transfer_dependency_events =
           std::move(transfer_dependency_events)]() mutable {
        absl::Status status = xla::GetErrors(transfer_dependency_events);
        if (!status.ok()) {
          if (allocation_event) {
            std::move(allocation_event)(status);
          }
          definition_event_promise.SetError(status);
          src_usage_event_promise.SetError(status);
          return;
        }

        src_raw_buffer->CopyTo(
            std::move(dst_raw_buffer), std::move(definition_event_promise),
            std::move(src_usage_event_promise), std::move(allocation_event));
      },
      async_work_runner);
  launcher.AddDependency(events_span);
  launcher.AddDependency(control_deps);
}

namespace {

// Selects which buffer a `StridedGather` indexes during a slice transfer.
enum class SliceTransferKind {
  // `gather` indexes the source buffer; the destination buffer is compact.
  kGather,
  // `gather` indexes the destination buffer; the source buffer is compact.
  kScatter,
};

// Returns true if `memory_space` is backed by host or swap memory rather than
// accelerator device memory.
bool IsHostMemorySpace(CommonPjRtClient* client,
                       PjRtMemorySpace* memory_space) {
  return IsSwapMemorySpace(memory_space) || client->IsOnCpu(memory_space);
}

// Validates that `src` and `dst` belong to the same client and form a supported
// memory-space pair for slice transfers.
absl::Status ValidateSliceMemorySpaces(absl::string_view op_name,
                                       PjRtMemorySpace* src,
                                       PjRtMemorySpace* dst) {
  if (src->client() != dst->client()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s requires source and destination memory spaces to belong to the "
        "same client (src: %s, dst: %s).",
        op_name, src->DebugString(), dst->DebugString()));
  }
  CommonPjRtClient* const client =
      absl::down_cast<CommonPjRtClient*>(src->client());
  if (!IsHostMemorySpace(client, src) && !IsHostMemorySpace(client, dst)) {
    return absl::UnimplementedError(absl::StrFormat(
        "%s is not supported for memory spaces (src: %s, dst: %s).", op_name,
        src->DebugString(), dst->DebugString()));
  }
  return absl::OkStatus();
}

// Returns true if `shape` is dynamic or carries a dynamic shape metadata
// prefix (which `Layout::Equal` does not compare).
bool HasDynamicShapeOrMetadataPrefix(const Shape& shape) {
  return shape.is_dynamic() ||
         (shape.has_layout() &&
          shape.layout().dynamic_shape_metadata_prefix_bytes() != 0);
}

// Validates that `src_shape` and `dst_shape` are static without dynamic shape
// metadata prefixes and have the same on-device layout, ignoring the layout's
// memory space (since PJRT tracks memory space separately, e.g. GPU host
// buffers carry `Layout::kHostMemorySpace`).
absl::Status ValidateSliceLayouts(absl::string_view op_name,
                                  const Shape& src_shape,
                                  const Shape& dst_shape) {
  if (HasDynamicShapeOrMetadataPrefix(src_shape) ||
      HasDynamicShapeOrMetadataPrefix(dst_shape)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s does not support dynamic shapes or dynamic shape metadata prefixes "
        "(src: %s, dst: %s).",
        op_name, src_shape.ToString(/*print_layout=*/true),
        dst_shape.ToString(/*print_layout=*/true)));
  }
  if (src_shape.IsArray() != dst_shape.IsArray() ||
      !LayoutUtil::LayoutsInShapesEqual(src_shape, dst_shape,
                                        Layout::Equal().IgnoreMemorySpace())) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s requires source and destination shapes to have the same layout "
        "ignoring memory space (src: %s, dst: %s).",
        op_name, src_shape.ToString(/*print_layout=*/true),
        dst_shape.ToString(/*print_layout=*/true)));
  }
  return absl::OkStatus();
}

// Validates raw buffer pointers, memory spaces, `gather` bounds against the
// strided buffer, and compact buffer capacity for a slice transfer.
absl::Status ValidateSliceTransfer(absl::string_view op_name,
                                   const StridedGather& gather,
                                   const PjRtRawBufferInterface* src_raw_buffer,
                                   const PjRtRawBufferInterface* dst_raw_buffer,
                                   SliceTransferKind kind) {
  if (src_raw_buffer == nullptr) {
    return absl::InvalidArgumentError("src_raw_buffer cannot be null");
  }
  if (dst_raw_buffer == nullptr) {
    return absl::InvalidArgumentError("dst_raw_buffer cannot be null");
  }
  ABSL_RETURN_IF_ERROR(ValidateSliceMemorySpaces(
      op_name, src_raw_buffer->memory_space(), dst_raw_buffer->memory_space()));
  const PjRtRawBufferInterface& strided_buffer =
      kind == SliceTransferKind::kScatter ? *dst_raw_buffer : *src_raw_buffer;
  const PjRtRawBufferInterface& compact_buffer =
      kind == SliceTransferKind::kScatter ? *src_raw_buffer : *dst_raw_buffer;
  ABSL_RETURN_IF_ERROR(
      gather.ValidateBounds(strided_buffer.GetOnDeviceSizeInBytes()));
  const int64_t slice_size = gather.num_chunks() * gather.chunk_size();
  if (compact_buffer.GetOnDeviceSizeInBytes() < slice_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "%s compact buffer size is smaller than slice size "
        "(buffer_bytes: %zu, slice_bytes: %d).",
        op_name, compact_buffer.GetOnDeviceSizeInBytes(), slice_size));
  }
  return absl::OkStatus();
}

// Propagates `status` to `allocation_event` (at most once) and to any non-null
// definition and source-usage promises.
void NotifySliceError(
    PjRtDeviceEventPromiseRef& definition_event_promise,
    PjRtDeviceEventPromiseRef& src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&>& allocation_event,
    const absl::Status& status) {
  if (allocation_event) {
    std::exchange(allocation_event, nullptr)(status);
  }
  if (definition_event_promise) {
    definition_event_promise.SetError(status);
  }
  if (src_usage_event_promise) {
    src_usage_event_promise.SetError(status);
  }
}

// Appends `buffer`'s raw-buffer async value to `dependencies` when `client`
// includes it in buffer readiness (e.g., async host pinning on TPU). Skipped on
// clients where a failed execution may leave the raw buffer unconstructed and
// report the error only through definition events.
void AppendHostBufferReadyEvent(const CommonPjRtClient* client,
                                PjRtRawBufferInterface& buffer,
                                PjRtDeviceEventRefVector& dependencies) {
  if (!client->include_raw_buffer_in_ready_event()) {
    return;
  }
  PjRtDeviceEventPtr raw_av = buffer.GetRawBufferAsyncValue();
  if (raw_av && raw_av.state() != PJRT_DeviceEvent_State_Ready) {
    dependencies.push_back(raw_av.CopyRef());
  }
}

// Synchronously copies a non-empty strided slice between ready host or swap raw
// buffers, using `gather` to index the side selected by `kind`.
absl::Status CopyHostOrSwapSlice(CommonPjRtClient* client,
                                 const PjRtRawBufferInterface& src_raw_buffer,
                                 PjRtRawBufferInterface& dst_raw_buffer,
                                 const StridedGather& gather,
                                 SliceTransferKind kind) {
  const SwapRawBuffer* src_swap = src_raw_buffer.down_cast<SwapRawBuffer>();
  SwapRawBuffer* dst_swap = dst_raw_buffer.down_cast<SwapRawBuffer>();
  const uint8_t* src_ptr =
      src_swap == nullptr
          ? static_cast<const uint8_t*>(src_raw_buffer.GetHostPointer())
          : nullptr;
  uint8_t* dst_ptr =
      dst_swap == nullptr
          ? static_cast<uint8_t*>(dst_raw_buffer.GetHostPointer())
          : nullptr;
  if ((src_swap == nullptr && src_ptr == nullptr) ||
      (dst_swap == nullptr && dst_ptr == nullptr)) {
    return absl::UnimplementedError(
        absl::StrFormat("Slice operation requires accessible host pointers "
                        "(src_memory_space: %s, dst_memory_space: %s).",
                        src_raw_buffer.memory_space()->DebugString(),
                        dst_raw_buffer.memory_space()->DebugString()));
  }

  if (kind == SliceTransferKind::kGather && src_ptr != nullptr &&
      dst_ptr != nullptr && gather.num_chunks() > 1) {
    ABSL_ASSIGN_OR_RETURN(std::shared_ptr<TransposePlan> plan,
                     gather.CreateTransposePlan(
                         [client](const TransposePlan::Options& options) {
                           return client->GetTransposePlan(options);
                         }));
    plan->Execute(src_ptr + gather.spec().src_byte_offset, dst_ptr);
    return absl::OkStatus();
  }

  int64_t compact_offset = 0;
  for (const StridedGather::Chunk& chunk : gather.chunks()) {
    const int64_t src_offset =
        kind == SliceTransferKind::kScatter ? compact_offset : chunk.offset;
    const int64_t dst_offset =
        kind == SliceTransferKind::kScatter ? chunk.offset : compact_offset;
    if (src_swap != nullptr && dst_swap != nullptr) {
      ABSL_RETURN_IF_ERROR(src_swap->CopyToSwapSync(*dst_swap, src_offset,
                                               dst_offset, chunk.size));
    } else if (src_swap != nullptr) {
      ABSL_RETURN_IF_ERROR(src_swap->CopyToHostSync(dst_ptr + dst_offset, src_offset,
                                               chunk.size));
    } else if (dst_swap != nullptr) {
      ABSL_RETURN_IF_ERROR(dst_swap->CopyFromHostSync(src_ptr + src_offset,
                                                 dst_offset, chunk.size));
    } else {
      std::memcpy(dst_ptr + dst_offset, src_ptr + src_offset, chunk.size);
    }
    compact_offset += chunk.size;
  }
  return absl::OkStatus();
}

// Returns the required byte alignment for partial DMA device offsets and sizes.
// Prefers GetDmaSizeAlignment() over GetDeviceAddressAlignment(): the latter
// reports zero-copy buffer-slice alignment (e.g., 256 bytes on GPU for library
// calls) rather than partial DMA granularity. Falls back to it only when
// GetDmaSizeAlignment() is unavailable.
size_t GetPartialDmaDeviceAlignment(const CommonPjRtClient& client) {
  if (std::optional<size_t> dma_size_align =
          client.raw_client()->GetDmaSizeAlignment();
      dma_size_align.has_value()) {
    return std::max<size_t>(1, *dma_size_align);
  }
  if (absl::StatusOr<size_t> dev_align =
          client.raw_client()->GetDeviceAddressAlignment();
      dev_align.ok()) {
    return std::max<size_t>(1, *dev_align);
  }
  return 1;
}

// Validates device-side partial DMA alignment of `gather` before allocating a
// destination buffer or donating a target buffer. Host-pointer alignment and
// sub-chunks split across `SwapRawBuffer` boundaries are checked later in
// `ValidatePartialDmaChunks` once the host buffer is ready.
absl::Status ValidateSliceDeviceAlignment(CommonPjRtClient* client,
                                          PjRtMemorySpace* src,
                                          PjRtMemorySpace* dst,
                                          const StridedGather& gather,
                                          SliceTransferKind kind) {
  const bool src_is_host = IsHostMemorySpace(client, src);
  const bool dst_is_host = IsHostMemorySpace(client, dst);
  if ((src_is_host && dst_is_host) || gather.num_chunks() == 0) {
    return absl::OkStatus();
  }
  const size_t device_alignment = GetPartialDmaDeviceAlignment(*client);
  if (device_alignment == 1) {
    return absl::OkStatus();
  }
  if (gather.chunk_size() % device_alignment != 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Partial DMA chunk size is not aligned to %zu bytes (size: %d).",
        device_alignment, gather.chunk_size()));
  }
  const bool device_is_strided =
      kind == SliceTransferKind::kGather ? !src_is_host : !dst_is_host;
  if (!device_is_strided) {
    // Compact device offsets are multiples of `chunk_size()`, checked above.
    return absl::OkStatus();
  }
  const StridedGather::Spec& spec = gather.spec();
  if (spec.src_byte_offset % device_alignment != 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Partial DMA device offset is not aligned to %zu bytes "
                        "(device_offset: %d).",
                        device_alignment, spec.src_byte_offset));
  }
  for (size_t i = 0; i < spec.counts.size(); ++i) {
    if (spec.counts[i] > 1 &&
        spec.src_byte_strides[i] % device_alignment != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Partial DMA device stride is not aligned to %zu bytes "
          "(dim: %zu, stride: %d).",
          device_alignment, i, spec.src_byte_strides[i]));
    }
  }
  return absl::OkStatus();
}

// Validates partial DMA alignment before enqueueing chunks so backends that
// round sub-granule DMA transfers up (such as TPU) cannot overwrite adjacent
// live bytes in the destination buffer.
template <typename ChunkT>
absl::Status ValidatePartialDmaChunks(const CommonPjRtClient& client,
                                      absl::Span<const ChunkT> chunks) {
  const size_t host_alignment =
      std::max<size_t>(1, client.raw_client()->GetDmaHostAlignment());
  const size_t device_alignment = GetPartialDmaDeviceAlignment(client);
  if (device_alignment == 1 && host_alignment == 1) {
    return absl::OkStatus();
  }
  for (const ChunkT& chunk : chunks) {
    if (chunk.device_offset % device_alignment != 0 ||
        chunk.data.size() % device_alignment != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Partial DMA chunk is not aligned to %zu bytes "
          "(device_offset: %d, size: %zu).",
          device_alignment, chunk.device_offset, chunk.data.size()));
    }
    const uintptr_t host_addr = reinterpret_cast<uintptr_t>(chunk.data.data());
    if (host_addr % host_alignment != 0) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Partial DMA host pointer is not aligned to %zu bytes "
          "(misalignment: %zu).",
          host_alignment, host_addr % host_alignment));
    }
  }
  return absl::OkStatus();
}

// Flattens `gather` into validated offset-bearing DMA chunks referencing a
// ready `host_buffer`, splitting across `SwapRawBuffer` chunk boundaries when
// applicable. `gather` indexes `host_buffer` when `host_is_strided` is true and
// the device buffer otherwise.
template <typename ChunkT>
absl::StatusOr<absl::InlinedVector<ChunkT, 8>> BuildSliceDmaChunks(
    const CommonPjRtClient& client, PjRtRawBufferInterface& host_buffer,
    const StridedGather& gather, bool host_is_strided) {
  using SpanT = decltype(ChunkT::data);
  SwapRawBuffer* swap_buffer = host_buffer.down_cast<SwapRawBuffer>();
  uint8_t* host_ptr = swap_buffer == nullptr
                          ? static_cast<uint8_t*>(host_buffer.GetHostPointer())
                          : nullptr;
  if (swap_buffer == nullptr && host_ptr == nullptr) {
    return absl::UnimplementedError(
        absl::StrFormat("Slice operation requires an accessible host pointer "
                        "(memory_space: %s).",
                        host_buffer.memory_space()->DebugString()));
  }
  absl::InlinedVector<ChunkT, 8> chunks;
  chunks.reserve(gather.num_chunks());
  int64_t compact_offset = 0;
  for (const StridedGather::Chunk& gather_chunk : gather.chunks()) {
    const int64_t host_offset =
        host_is_strided ? gather_chunk.offset : compact_offset;
    const int64_t device_offset =
        host_is_strided ? compact_offset : gather_chunk.offset;
    if (swap_buffer != nullptr) {
      ABSL_RETURN_IF_ERROR(swap_buffer->ForEachChunk(
          host_offset, gather_chunk.size,
          [&chunks, device_offset](absl::Span<uint8_t> span,
                                   int64_t rel_offset) {
            ChunkT chunk = {
                .data = SpanT(span.data(), span.size()),
                .device_offset = device_offset + rel_offset,
            };
            chunks.push_back(chunk);
          }));
    } else {
      ChunkT chunk = {
          .data = SpanT(host_ptr + host_offset, gather_chunk.size),
          .device_offset = device_offset,
      };
      chunks.push_back(chunk);
    }
    compact_offset += gather_chunk.size;
  }
  ABSL_RETURN_IF_ERROR(
      ValidatePartialDmaChunks(client, absl::MakeConstSpan(chunks)));
  return chunks;
}

// Returns true if `host_buffer` should bypass batched direct DMA on GPU so the
// `CopyRaw*` fallback can stage unpinned host memory. Queries DMA-mapping state
// once for the full contiguous buffer rather than per chunk.
bool ShouldStageSliceHostBuffer(const CommonPjRtClient& client,
                                const PjRtRawBufferInterface& host_buffer,
                                int64_t chunk_size) {
  if (!IsGpuId(client.platform_id()) ||
      !client.should_stage_host_to_device_transfers() ||
      chunk_size >= (int64_t{1} << 30) ||
      host_buffer.down_cast<SwapRawBuffer>() != nullptr) {
    return false;
  }
  const void* host_ptr = host_buffer.GetHostPointer();
  const size_t host_size = host_buffer.GetOnDeviceSizeInBytes();
  return host_ptr != nullptr && host_size > 0 &&
         !client.raw_client()->IsDmaMapped(host_ptr, host_size);
}

// Attempts to enqueue `chunks` via `device_buffer`'s batched chunk-copy hook,
// returning `std::nullopt` if unsupported or if `host_buffer` needs staging.
template <typename ChunkT>
std::optional<absl::StatusOr<PjRtDeviceEventRef>> TryBatchedSliceDma(
    const CommonPjRtClient& client, const PjRtRawBufferInterface& host_buffer,
    int64_t chunk_size, PjRtRawBufferInterface& device_buffer,
    absl::Span<const ChunkT> chunks, PjRtDeviceEventRefVector dependencies,
    PjRtDeviceEventRefVector control_deps) {
  auto* common_device = device_buffer.down_cast<CommonPjRtRawBufferImpl>();
  if (common_device == nullptr ||
      ShouldStageSliceHostBuffer(client, host_buffer, chunk_size)) {
    return std::nullopt;
  }
  if constexpr (std::is_same_v<ChunkT,
                               CommonPjRtRawBufferImpl::HostToDeviceChunk>) {
    return common_device->CopyChunksFromHostToDeviceAndReturnEvent(
        chunks, std::move(dependencies), std::move(control_deps));
  } else {
    return common_device->CopyChunksFromDeviceToHostAndReturnEvent(
        chunks, std::move(dependencies), std::move(control_deps));
  }
}

// Schedules a non-empty H2D or D2H slice transfer between `host_raw_buffer` and
// `device_raw_buffer`, using `TryBatchedSliceDma` eagerly when the host buffer
// is already ready and otherwise deferring until `transfer_dependency_events`
// and `control_deps` complete (retrying batched DMA before falling back to
// per-chunk `CopyRaw*`). Errors in `control_deps` are ignored.
template <typename ChunkT>
void ScheduleDeviceSliceTransfer(
    CommonPjRtClient* client,
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtDeviceEventRefVector control_deps, const StridedGather& gather,
    PjRtRawBufferRef host_raw_buffer, PjRtRawBufferRef device_raw_buffer,
    bool host_is_strided, PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  constexpr bool kIsH2d =
      std::is_same_v<ChunkT, CommonPjRtRawBufferImpl::HostToDeviceChunk>;
  PjRtDeviceEventPtr host_av = host_raw_buffer->GetRawBufferAsyncValue();
  const bool host_buffer_ready =
      !host_av || host_av.state() == PJRT_DeviceEvent_State_Ready;

  std::optional<absl::InlinedVector<ChunkT, 8>> prebuilt_chunks;
  if (host_buffer_ready) {
    absl::StatusOr<absl::InlinedVector<ChunkT, 8>> chunks =
        BuildSliceDmaChunks<ChunkT>(*client, *host_raw_buffer, gather,
                                    host_is_strided);
    if (!chunks.ok()) {
      NotifySliceError(definition_event_promise, src_usage_event_promise,
                       allocation_event, chunks.status());
      return;
    }
    if (std::optional<absl::StatusOr<PjRtDeviceEventRef>> maybe_event =
            TryBatchedSliceDma<ChunkT>(*client, *host_raw_buffer,
                                       gather.chunk_size(), *device_raw_buffer,
                                       *chunks, transfer_dependency_events,
                                       control_deps);
        maybe_event.has_value()) {
      internal::SignalAllocationEventWhenReady(
          client->async_work_runner(), maybe_event->status(),
          std::move(transfer_dependency_events), std::move(allocation_event));
      if constexpr (kIsH2d) {
        internal::CompleteCopyWithEvent(
            *std::move(maybe_event), std::move(host_raw_buffer),
            std::move(device_raw_buffer), std::move(definition_event_promise),
            std::move(src_usage_event_promise));
      } else {
        internal::CompleteCopyWithEvent(
            *std::move(maybe_event), std::move(host_raw_buffer),
            std::move(device_raw_buffer), std::move(src_usage_event_promise),
            std::move(definition_event_promise));
      }
      return;
    }
    prebuilt_chunks = *std::move(chunks);
  } else {
    // Wait for async host buffer pinning (e.g., TPU AllocateHostBuffer), but
    // never wait on device_raw_buffer before firing allocation_event because
    // deferred device allocations are gated on allocation_event.
    AppendHostBufferReadyEvent(client, *host_raw_buffer,
                               transfer_dependency_events);
  }

  if (auto* common_device =
          device_raw_buffer->down_cast<CommonPjRtRawBufferImpl>()) {
    common_device->MaterializeAllocationEvent();
  }

  PjRtDeviceEventSpan deps_span(transfer_dependency_events);
  ScopedLauncher launcher(
      [client, host_raw_buffer = std::move(host_raw_buffer),
       device_raw_buffer = std::move(device_raw_buffer), gather,
       host_is_strided, prebuilt_chunks = std::move(prebuilt_chunks),
       definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       allocation_event = std::move(allocation_event),
       transfer_dependency_events =
           std::move(transfer_dependency_events)]() mutable {
        if (absl::Status status = xla::GetErrors(transfer_dependency_events);
            !status.ok()) {
          NotifySliceError(definition_event_promise, src_usage_event_promise,
                           allocation_event, status);
          return;
        }
        const bool already_tried_batched = prebuilt_chunks.has_value();
        if (!already_tried_batched) {
          absl::StatusOr<absl::InlinedVector<ChunkT, 8>> chunks =
              BuildSliceDmaChunks<ChunkT>(*client, *host_raw_buffer, gather,
                                          host_is_strided);
          if (!chunks.ok()) {
            NotifySliceError(definition_event_promise, src_usage_event_promise,
                             allocation_event, chunks.status());
            return;
          }
          prebuilt_chunks = *std::move(chunks);
        }
        if (allocation_event) {
          std::exchange(allocation_event, nullptr)(absl::OkStatus());
        }
        std::optional<absl::StatusOr<PjRtDeviceEventRef>> maybe_event;
        if (!already_tried_batched) {
          maybe_event = TryBatchedSliceDma<ChunkT>(
              *client, *host_raw_buffer, gather.chunk_size(),
              *device_raw_buffer, *prebuilt_chunks, /*dependencies=*/{},
              /*control_deps=*/{});
        }
        absl::StatusOr<PjRtDeviceEventRef> transfer_event =
            maybe_event.has_value()
                ? *std::move(maybe_event)
                : internal::CopyChunksWithEvents(
                      device_raw_buffer->memory_space(),
                      absl::MakeConstSpan(*prebuilt_chunks),
                      [&device_raw_buffer](const ChunkT& chunk) {
                        if constexpr (kIsH2d) {
                          return device_raw_buffer
                              ->CopyRawHostToDeviceAndReturnEvent(
                                  chunk.data.data(), chunk.device_offset,
                                  chunk.data.size());
                        } else {
                          return device_raw_buffer
                              ->CopyRawDeviceToHostAndReturnEvent(
                                  chunk.data.data(), chunk.device_offset,
                                  chunk.data.size());
                        }
                      });
        if constexpr (kIsH2d) {
          internal::CompleteCopyWithEvent(
              std::move(transfer_event), std::move(host_raw_buffer),
              std::move(device_raw_buffer), std::move(definition_event_promise),
              std::move(src_usage_event_promise));
        } else {
          internal::CompleteCopyWithEvent(
              std::move(transfer_event), std::move(host_raw_buffer),
              std::move(device_raw_buffer), std::move(src_usage_event_promise),
              std::move(definition_event_promise));
        }
      },
      client->async_work_runner());
  launcher.AddDependency(deps_span);
  launcher.AddDependency(control_deps);
}

// Validates and asynchronously schedules a slice gather or scatter once
// `transfer_dependency_events`, `control_deps`, and any required host
// allocation events are ready. Errors in `control_deps` are ignored.
void ScheduleSliceTransfer(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtDeviceEventRefVector control_deps, const StridedGather& gather,
    PjRtRawBufferRef src_raw_buffer, PjRtRawBufferRef dst_raw_buffer,
    SliceTransferKind kind, PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  const absl::string_view op_name = kind == SliceTransferKind::kScatter
                                        ? "ScheduleUpdateSlice"
                                        : "ScheduleCopySliceTo";
  if (absl::Status status = ValidateSliceTransfer(
          op_name, gather, src_raw_buffer.get(), dst_raw_buffer.get(), kind);
      !status.ok()) {
    NotifySliceError(definition_event_promise, src_usage_event_promise,
                     allocation_event, status);
    return;
  }

  CommonPjRtClient* const client = absl::down_cast<CommonPjRtClient*>(
      src_raw_buffer->memory_space()->client());
  const bool src_is_host =
      IsHostMemorySpace(client, src_raw_buffer->memory_space());
  const bool dst_is_host =
      IsHostMemorySpace(client, dst_raw_buffer->memory_space());
  if (kind == SliceTransferKind::kGather && dst_is_host) {
    // Wait for newly allocated host destinations (e.g., GPU pinned_host from a
    // compute-synchronized allocator) so prior work on recycled memory finishes
    // before we write into it.
    absl::StatusOr<PjRtDeviceEventRef> dst_alloc_event =
        dst_raw_buffer->MakeAllocationReadyEvent();
    if (!dst_alloc_event.ok()) {
      NotifySliceError(definition_event_promise, src_usage_event_promise,
                       allocation_event, dst_alloc_event.status());
      return;
    }
    if (dst_alloc_event->ptr() &&
        dst_alloc_event->ptr().state() != PJRT_DeviceEvent_State_Ready) {
      transfer_dependency_events.push_back(*std::move(dst_alloc_event));
    }
  }
  if (gather.num_chunks() > 0 && !dst_is_host) {
    ScheduleDeviceSliceTransfer<CommonPjRtRawBufferImpl::HostToDeviceChunk>(
        client, std::move(transfer_dependency_events), std::move(control_deps),
        gather, std::move(src_raw_buffer), std::move(dst_raw_buffer),
        /*host_is_strided=*/kind == SliceTransferKind::kGather,
        std::move(definition_event_promise), std::move(src_usage_event_promise),
        std::move(allocation_event));
    return;
  }
  if (gather.num_chunks() > 0 && !src_is_host) {
    ScheduleDeviceSliceTransfer<CommonPjRtRawBufferImpl::DeviceToHostChunk>(
        client, std::move(transfer_dependency_events), std::move(control_deps),
        gather, std::move(dst_raw_buffer), std::move(src_raw_buffer),
        /*host_is_strided=*/kind == SliceTransferKind::kScatter,
        std::move(definition_event_promise), std::move(src_usage_event_promise),
        std::move(allocation_event));
    return;
  }

  if (src_is_host) {
    AppendHostBufferReadyEvent(client, *src_raw_buffer,
                               transfer_dependency_events);
  }
  if (kind == SliceTransferKind::kScatter && dst_is_host) {
    AppendHostBufferReadyEvent(client, *dst_raw_buffer,
                               transfer_dependency_events);
  }

  PjRtDeviceEventSpan deps_span(transfer_dependency_events);
  ScopedLauncher launcher(
      [client, src_raw_buffer = std::move(src_raw_buffer),
       dst_raw_buffer = std::move(dst_raw_buffer), gather, kind,
       definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       allocation_event = std::move(allocation_event),
       transfer_dependency_events =
           std::move(transfer_dependency_events)]() mutable {
        if (absl::Status status = xla::GetErrors(transfer_dependency_events);
            !status.ok()) {
          NotifySliceError(definition_event_promise, src_usage_event_promise,
                           allocation_event, status);
          return;
        }
        if (allocation_event) {
          std::exchange(allocation_event, nullptr)(absl::OkStatus());
        }
        if (gather.num_chunks() > 0) {
          if (absl::Status status = CopyHostOrSwapSlice(
                  client, *src_raw_buffer, *dst_raw_buffer, gather, kind);
              !status.ok()) {
            NotifySliceError(definition_event_promise, src_usage_event_promise,
                             allocation_event, status);
            return;
          }
        }
        if (src_usage_event_promise) {
          src_usage_event_promise.SetReady();
        }
        if (definition_event_promise) {
          definition_event_promise.SetReady();
        }
      },
      client->async_work_runner());
  launcher.AddDependency(deps_span);
  launcher.AddDependency(control_deps);
}

}  // namespace

void CommonPjRtRawBufferImpl::ScheduleCopySliceTo(
    PjRtDeviceEventRefVector transfer_dependency_events,
    const StridedGather& gather, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    absl::AnyInvocable<void(absl::Status) &&> allocation_event) {
  ScheduleSliceTransfer(
      std::move(transfer_dependency_events), /*control_deps=*/{}, gather,
      tsl::FormRef(this), std::move(dst_raw_buffer), SliceTransferKind::kGather,
      std::move(definition_event_promise), std::move(src_usage_event_promise),
      std::move(allocation_event));
}

void CommonPjRtRawBufferImpl::ScheduleUpdateSlice(
    PjRtDeviceEventRefVector transfer_dependency_events,
    PjRtDeviceEventRefVector control_deps, const StridedGather& gather,
    PjRtRawBufferRef src_raw_buffer,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise) {
  ScheduleSliceTransfer(
      std::move(transfer_dependency_events), std::move(control_deps), gather,
      std::move(src_raw_buffer), tsl::FormRef(this),
      SliceTransferKind::kScatter, std::move(definition_event_promise),
      std::move(src_usage_event_promise),
      /*allocation_event=*/{});
}

void CommonPjRtBufferImpl::CopyToRemoteDevice(
    Future<std::string> serialized_descriptor, RemoteSendCallback on_done) {
  if (IsSwapMemorySpace(memory_space())) {
    on_done(absl::UnimplementedError(
                "CopyToRemoteDevice is not supported for swap memory space."),
            /*sends_were_enqueued=*/false);
    return;
  }
  auto* common_client = absl::down_cast<CommonPjRtClient*>(client());
  PjRtDeviceEventRefVector definition_events;
  PjRtDeviceEventPromiseRef usage_event_promise;
  PjRtRawBufferRef raw_buffer;
  auto hold_status = AcquireScopedRawBuffer(
      [&](PjRtRawBufferRef buf_raw_buffer,
          PjRtDeviceEventRefVector buf_definition_events)
          -> absl::StatusOr<PjRtDeviceEventRef> {
        raw_buffer = std::move(buf_raw_buffer);
        definition_events = std::move(buf_definition_events);
        PjRtDeviceEventRef usage_event;
        if (common_client->event_tracking_enabled()) {
          // Dependencies are added later either to the src_buffer_ptr's
          // definition events if they are not yet available, and to a boxcar's
          // ready event once the send is added to a boxcar.
          const auto& current_anno =
              tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation();
          std::string op_name =
              !current_anno.pending_op_name.empty()
                  ? absl::StrCat(" Op:", current_anno.pending_op_name)
                  : "";
          ABSL_ASSIGN_OR_RETURN(
              std::tie(usage_event_promise, usage_event),
              common_client->CreateLinkedEventPromise(
                  memory_space(), absl::StrCat("RemoteSend", op_name)));
        } else {
          ABSL_ASSIGN_OR_RETURN(std::tie(usage_event_promise, usage_event),
                           common_client->CreateLinkedEventPromise(
                               memory_space(), "CopyToRemoteDevice"));
        }
        return usage_event;
      },
      "CopyToRemoteDevice()");
  if (!hold_status.ok()) {
    on_done(hold_status, /*sends_were_enqueued=*/false);
    return;
  }

  common_client->ScheduleRemoteSend(
      memory_space(), std::move(raw_buffer), std::move(definition_events),
      std::move(usage_event_promise), std::move(serialized_descriptor),
      std::move(on_done));
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> CommonPjRtBufferImpl::Bitcast(
    xla::PrimitiveType element_type, absl::Span<const int64_t> dims,
    const Layout* device_layout) {
  if (!primitive_util::IsArrayType(on_device_shape_->element_type()) ||
      !primitive_util::IsArrayType(element_type)) {
    return InvalidArgument("Bitcast can only be used on array types.");
  }
  ABSL_ASSIGN_OR_RETURN(const Shape shape,
                   ShapeUtil::MakeValidatedShape(element_type, dims));
  ABSL_ASSIGN_OR_RETURN(Shape new_on_device_shape,
                   client()->MakeDefaultShapeForMemorySpace(
                       memory_space(), shape, device_layout));
  if (ShapeUtil::ArraySize(*on_device_shape_) !=
      ShapeUtil::ArraySize(new_on_device_shape)) {
    return InvalidArgument(
        "Bitcast requires a new on-device shape to have the same size of %d "
        "bytes, but got %d bytes.",
        ShapeUtil::ArraySize(*on_device_shape_),
        ShapeUtil::ArraySize(new_on_device_shape));
  }

  std::unique_ptr<AbstractTrackedDeviceBuffer> device_buffer = ReleaseBuffer();
  if (device_buffer == nullptr) {
    return InvalidArgument("Bitcast was called on deleted or donated buffer.");
  }
  return std::make_unique<CommonPjRtBufferImpl>(
      std::make_shared<const Shape>(std::move(new_on_device_shape)),
      std::move(device_buffer), memory_space());
}

absl::Status CommonPjRtClient::PrepareArguments(
    const ExecuteOptions& options,
    absl::Span<PjRtBuffer* const> argument_handles,
    absl::Span<int const> donated_params, PjRtDeviceEventRefVector& extra_deps,
    PjRtDeviceEventRefVector& control_deps,
    absl::InlinedVector<PjRtRawBufferRef, 4>& input_buffers,
    absl::InlinedVector<CommonPjRtBuffer::ScopedHold, 4>& device_buffers,
    PjRtDevice* device, int replica, int partition,
    absl::Span<const Shape> parameter_device_shapes, bool& is_error,
    bool allow_fallback_for_donation) {
  absl::flat_hash_set<void*> extra_deps_seen;
  absl::flat_hash_set<void*> control_deps_seen;
  if (argument_handles.size() != parameter_device_shapes.size()) {
    return InvalidArgument(
        "Execution supplied %d arguments but compiled program expected %d",
        argument_handles.size(), parameter_device_shapes.size());
  }
  input_buffers.reserve(argument_handles.size());
  device_buffers.reserve(argument_handles.size());
  auto donate_it = donated_params.begin();
  {
    tsl::profiler::TraceMe t2("Handle inputs");
    // State for `TestBufferDonationClashes`.
    absl::flat_hash_map<const void*, std::pair<bool, int>> donation_clashes;
    donation_clashes.reserve(argument_handles.size());
    // The first element is the argument index of the donated buffer, and the
    // second element is the size in bytes of the donated buffer.
    std::vector<std::pair<int, size_t>> donated_buffer_stats;
    for (int i = 0; i < argument_handles.size(); ++i) {
      PjRtBuffer* handle = argument_handles[i];
      if (IsSwapMemorySpace(handle->memory_space())) {
        return InvalidArgument(
            "Buffer passed to Execute() as argument %d to replica %d is in "
            "swap memory space, which cannot be used for execution.",
            i, replica);
      }
      if (handle->device() != device) {
        return InvalidArgument(
            "Buffer passed to Execute() as argument %d to replica %d is on "
            "device %s, but replica is assigned to device %s.",
            i, replica, handle->device()->DebugString(), device->DebugString());
      }

      const Shape& expected_shape = parameter_device_shapes[i];
      const Shape& on_device_shape = handle->on_device_shape();

      if (options.strict_shape_checking &&
          // Skip shape check for non-array shapes (e.g. tuples).
          expected_shape.IsArray() && on_device_shape.IsArray() &&
          // Dynamic shapes cannot be compared directly.
          expected_shape.is_static() && on_device_shape.is_static() &&
          !xla::Shape::Equal().IgnoreMemorySpaceInLayout()(expected_shape,
                                                           on_device_shape)) {
        return InvalidArgument(
            "Buffer passed to Execute() as argument %d to replica %d has "
            "unexpected shape: %s (expected %s).",
            i, replica, on_device_shape.ToString(/*print_layout=*/true),
            expected_shape.ToString(/*print_layout=*/true));
      }

      const bool donated_param =
          donate_it != donated_params.end() && *donate_it == i;
      if (donated_param) {
        ++donate_it;
      }
      const bool donation_denied_at_runtime =
          options.non_donatable_input_indices.contains(i);
      if (donated_param && donation_denied_at_runtime &&
          on_device_shape.has_layout() &&
          on_device_shape.layout().memory_space() == Layout::kHostMemorySpace) {
        return absl::UnimplementedError(
            "pinned_host buffers do not support donation denial at runtime via "
            "`ExecuteOptions::non_donatable_input_indices`");
      }
      bool must_donate = donated_param && !donation_denied_at_runtime;

      auto strip_dynamic_shape_metadata = [&](PjRtRawBufferRef actual_buffer)
          -> absl::StatusOr<PjRtRawBufferRef> {
        if (!on_device_shape.is_dynamic()) {
          return actual_buffer;
        }
        auto* client = absl::down_cast<CommonPjRtClient*>(
            actual_buffer->memory_space()->client());
        auto ds_kind = client->GetDynamicShapeKind(
            actual_buffer->memory_space()->kind_id());

        absl::StatusOr<PjRtRawBufferRef> status_or_buffer;
        if (expected_shape.is_dynamic()) {
          if (ds_kind != PjRtDynamicShapeKind::kPrefix) {
            return actual_buffer;
          }
          if (!expected_shape.has_layout() ||
              expected_shape.layout().dynamic_shape_metadata_prefix_bytes() >
                  0) {
            return actual_buffer;
          }

          // Since the executable expects a dynamic shape without prefix
          // metadata (e.g., PadRealToStatic), it is safe
          // to slice up to the upper-bound allocation size of the buffer.
          status_or_buffer = xla::RemoveDynamicShapeMetadataPrefixIfPresent(
              actual_buffer, on_device_shape);
        } else {
          ABSL_ASSIGN_OR_RETURN(auto handle_logical_device_shape,
                           handle->logical_on_device_shape());
          status_or_buffer = xla::RemoveDynamicShapeMetadataIfPresent(
              actual_buffer, on_device_shape, handle_logical_device_shape,
              ds_kind);
        }
        if (!status_or_buffer.ok()) {
          absl::Status status = status_or_buffer.status();
          tsl::errors::AppendToMessage(
              &status, absl::StrCat("; Error when preparing the input buffer "
                                    "to Execute() as argument ",
                                    i, " to replica ", replica));
          return status;
        }
        return status_or_buffer;
      };

      auto accumulate_definition_events =
          [&](absl::Span<const PjRtDeviceEventRef> events) {
            for (const auto& ev : events) {
              if (ev) {
                switch (ev.ptr().state()) {
                  case PJRT_DeviceEvent_State_Error:
                    is_error = true;
                    ABSL_FALLTHROUGH_INTENDED;
                  case PJRT_DeviceEvent_State_Unavailable:
                    if (extra_deps_seen.insert(ev.ptr().ToC().device_event)
                            .second) {
                      extra_deps.push_back(ev);
                    }
                    break;
                  default:
                    break;
                }
              }
            }
          };

      if (auto* undonatable =
              dynamic_cast<UndonatableCommonPjRtBuffer*>(handle)) {
        if (must_donate) {
          return InvalidArgument(
              "Donation requested on UndonatableCommonPjRtBuffer for argument "
              "%d to replica %d.",
              i, replica);
        }
        ABSL_ASSIGN_OR_RETURN(
            auto actual_buffer,
            strip_dynamic_shape_metadata(
                undonatable->AcquireRawBufferRef("PrepareArguments")));
        // Extract definition events directly to enforce data dependencies
        // (blocking or aborting on errors) since standard PjRt holds are
        // bypassed.
        accumulate_definition_events(undonatable->definition_events());
        input_buffers.push_back(std::move(actual_buffer));
        // Push empty ScopedHold to maintain index parity with input_buffers;
        // this is ignored during usage event registration.
        device_buffers.emplace_back(
            CommonPjRtBuffer::ScopedHold::UninitializedTag{});
        continue;
      }

      auto* tfrt_buffer = absl::down_cast<CommonPjRtBufferImpl*>(handle);
      ABSL_RETURN_IF_ERROR(TestBufferDonationClashes(
          tfrt_buffer, donation_clashes, must_donate, i, replica, partition));
      if (allow_fallback_for_donation && must_donate) {
        // On CPU, we allow donation to succeed by introducing a copy. This was
        // added when enabling buffer donation on CPU since it turned out that a
        // number of users were holding external references to buffers that were
        // supposed to be donated. We may wish to tighten those semantics in the
        // future.
        device_buffers.emplace_back([&]() -> CommonPjRtBuffer::ScopedHold {
          auto result = tfrt_buffer->GetBufferWithHold(
              CommonPjRtBuffer::ScopedHold::kDonation);
          if (!result.ok()) {
            return tfrt_buffer->GetBufferWithHold(
                CommonPjRtBuffer::ScopedHold::kUsage);
          }
          return result;
        }());
      } else {
        device_buffers.emplace_back(tfrt_buffer->GetBufferWithHold(
            must_donate ? CommonPjRtBuffer::ScopedHold::kDonation
                        : CommonPjRtBuffer::ScopedHold::kUsage));
      }
      CommonPjRtBuffer::ScopedHold& hold = device_buffers.back();
      if (!hold.ok()) {
        return InvalidArgument(
            "Invalid buffer passed to Execute() as argument %d to replica %d: "
            "%s",
            i, replica, hold.status().ToString());
      }
      auto* device_buffer = hold.buffer();

      if (device_buffer->raw_buffer()) {
        ABSL_ASSIGN_OR_RETURN(
            PjRtRawBufferRef actual_buffer,
            strip_dynamic_shape_metadata(device_buffer->raw_buffer()));
        input_buffers.push_back(std::move(actual_buffer));
      } else {
        is_error = true;
      }

      // Definition events are never modified after buffer construction.
      accumulate_definition_events(device_buffer->definition_events());
      // If we are trying to donate this buffer, we must wait on its usage
      // events as well as its definition events to ensure that all reads on
      // this buffer (e.g., d2h transfer) have been completed before it can be
      // mutated. Usage holds on this buffer are excluded during a donation hold
      // so we know that its usage events won't be modified while we are
      // enqueueing, but we ignore any errors from usage events.
      if (hold.type() == CommonPjRtBuffer::ScopedHold::kDonation) {
        if (VLOG_IS_ON(1)) {
          ABSL_ASSIGN_OR_RETURN(size_t on_device_size,
                           tfrt_buffer->GetOnDeviceSizeInBytes());
          donated_buffer_stats.emplace_back(std::make_pair(i, on_device_size));
        }
        for (const auto& ev : device_buffer->usage_events()) {
          if (ev.ptr().state() != PJRT_DeviceEvent_State_Unavailable) {
            continue;
          }
          if (control_deps_seen.insert(ev.ptr().ToC().device_event).second) {
            control_deps.push_back(ev);
          }
        }
      }
    }
    // Debug logging of buffer donation and input buffer shapes and size.
    if (VLOG_IS_ON(1)) {
      // Buffer donation information.
      if (!argument_handles.empty()) {
        LOG(INFO) << donated_buffer_stats.size() << " arguments out of total "
                  << argument_handles.size() << " arguments will be donated.";
        for (auto [index, buffer_size] : donated_buffer_stats) {
          LOG(INFO) << "Argument " << index << " with size " << buffer_size
                    << " will be donated.";
        }
      }
      // Input buffers shape and size.
      for (int i = 0; i < input_buffers.size(); ++i) {
        size_t buffer_size = input_buffers[i]->GetOnDeviceSizeInBytes();
        ABSL_ASSIGN_OR_RETURN(Shape actual_input_shape,
                         argument_handles[i]->logical_on_device_shape());
        VLOG(2) << "input buffer with index " << i
                << " has shape: " << actual_input_shape.ToString()
                << " and size: " << buffer_size;
      }
    }
  }

  return absl::OkStatus();
}

// If the output leaf shape is unbounded dynamic and aliases a donated input
// buffer with a concrete static shape, validates that the donated buffer is
// compatible with the output requirements and updates
// `output_device_shape_override` with the concrete shape.
static absl::Status MaybeOverrideUnboundedDynamicOutputShape(
    const CommonPjRtClient& client, const Shape& output_leaf_shape,
    absl::Span<PjRtBuffer* const> argument_handles, size_t parameter_number,
    const PjRtRawBufferRef& donated_raw_buffer,
    int expected_memory_space_kind_id, const Shape& output_device_shape,
    int output_index, std::optional<Shape>& output_device_shape_override) {
  if (!output_leaf_shape.is_unbounded_dynamic()) {
    return absl::OkStatus();
  }
  if (!donated_raw_buffer) {
    return absl::OkStatus();
  }
  if (parameter_number >= argument_handles.size()) {
    return absl::OkStatus();
  }
  const Shape& input_shape =
      argument_handles[parameter_number]->on_device_shape();
  if (!input_shape.is_static()) {
    return absl::OkStatus();
  }

  if (output_leaf_shape.dimensions().size() !=
          input_shape.dimensions().size() ||
      output_leaf_shape.element_type() != input_shape.element_type()) {
    return InvalidArgument(
        "Cannot use donated input shape %s to describe incompatible unbounded "
        "dynamic output %s (rank or element type mismatch)",
        input_shape.ToString(true), output_leaf_shape.ToString(true));
  }

  for (int d = 0; d < output_leaf_shape.dimensions().size(); ++d) {
    if (!output_leaf_shape.is_dynamic_dimension(d) &&
        output_leaf_shape.dimensions(d) != input_shape.dimensions(d)) {
      return InvalidArgument(
          "Cannot use donated input shape %s to describe incompatible "
          "unbounded dynamic output %s (dim %d mismatch)",
          input_shape.ToString(true), output_leaf_shape.ToString(true), d);
    }
  }

  if (donated_raw_buffer->memory_space()->kind_id() !=
      expected_memory_space_kind_id) {
    return InvalidArgument(
        "Cannot use donated input in memory space '%s' for unbounded dynamic "
        "output in memory space kind %d",
        donated_raw_buffer->memory_space()->kind(),
        expected_memory_space_kind_id);
  }

  ABSL_ASSIGN_OR_RETURN(int64_t expected_bytes,
                   client.GetOnDeviceBytesCount(
                       donated_raw_buffer->memory_space(), input_shape));
  size_t actual_bytes = donated_raw_buffer->GetOnDeviceSizeInBytes();
  if (expected_bytes < 0 ||
      actual_bytes != static_cast<size_t>(expected_bytes)) {
    return InvalidArgument(
        "Donated input allocation has size %zu, but concrete output shape %s "
        "requires %" PRId64 " bytes",
        actual_bytes, input_shape.ToString(true), expected_bytes);
  }

  if (!output_device_shape_override.has_value()) {
    output_device_shape_override = output_device_shape;
  }
  ShapeIndex output_index_path =
      output_device_shape.IsTuple() ? ShapeIndex{output_index} : ShapeIndex{};
  *ShapeUtil::GetMutableSubshape(&*output_device_shape_override,
                                 output_index_path) = input_shape;
  return absl::OkStatus();
}

absl::StatusOr<CommonPjRtClient::PreparedOutputBuffers>
CommonPjRtClient::AllocateOutputBuffersWithInputReuse(
    const Shape& output_device_shape,
    absl::Span<const CommonPjRtBuffer::ScopedHold> input_device_buffer_holds,
    absl::Span<PjRtBuffer* const> argument_handles,
    const HloInputOutputAliasConfig& alias_config, PjRtDevice* device,
    absl::Span<const int> output_memory_space_kind_ids,
    const ExecuteOptions& options) {
  tsl::profiler::TraceMe traceme("AllocateOutputBuffersWithInputReuse");
  VLOG(1) << "Creating an output buffer, which may be partially donated, with "
             "shape "
          << output_device_shape.ToString();
  absl::InlinedVector<PjRtRawBufferRef, 4> buffers;
  std::optional<Shape> output_device_shape_override;
  if (output_device_shape.IsTuple() &&
      output_device_shape.tuple_shapes().empty()) {
    return PreparedOutputBuffers{std::move(buffers)};
  }
  int num_input_pjrt_buffers = input_device_buffer_holds.size();
  absl::Span<const Shape> output_leaf_shapes =
      output_device_shape.IsTuple()
          ? absl::MakeSpan(output_device_shape.tuple_shapes())
          : absl::MakeSpan(&output_device_shape, 1);
  auto get_alias = [&](int i) {
    return output_device_shape.IsTuple() ? alias_config.GetAliasedParameter({i})
                                         : alias_config.GetAliasedParameter({});
  };
  buffers.resize(output_leaf_shapes.size());

  auto should_allocate_new_buffer =
      [&](std::optional<HloInputOutputAliasConfig::Alias> alias) -> bool {
    if (!alias.has_value()) {
      return true;
    }
    int parameter_index = alias->parameter_number;
    // Handle "Case 3." input
    // donation below. ^ denotes donation pair. i0,  i1^  ->   r0^ where
    // parameter_is_tupled_arguments=true
    //
    // e.g. For alias: {0, {1}, may-alias}
    // We should check the donation eligibility of the second buffer in the
    // input list.
    if (num_input_pjrt_buffers > 1 && alias->parameter_index.size() == 1) {
      parameter_index = alias->parameter_index[0];
    }
    if (input_device_buffer_holds[parameter_index].type() !=
        CommonPjRtBuffer::ScopedHold::kDonation) {
      return true;
    }
    auto& buffer =
        input_device_buffer_holds[parameter_index].buffer()->raw_buffer();
    return buffer && !buffer->is_mutable();
  };

  struct MemorySpacePendingAllocations {
    // Target memory space kind ID.
    int kind_id;
    // Resolved memory space on `device`.
    PjRtMemorySpace* memory_space;
    // Output tuple indices allocated in `memory_space`.
    absl::InlinedVector<int, 16> output_indices;
    // Output leaf shapes corresponding to `output_indices`.
    absl::InlinedVector<const Shape*, 16> shapes;
    // Requested byte sizes corresponding to `output_indices`.
    absl::InlinedVector<size_t, 16> sizes_bytes;
  };

  absl::InlinedVector<MemorySpacePendingAllocations, 2> pending_by_memory_space;
  auto find_or_create_pending =
      [&](int kind_id) -> absl::StatusOr<MemorySpacePendingAllocations*> {
    if (kind_id == SwapMemorySpace::kKindId) {
      return InvalidArgument(
          "Cannot allocate execution output in swap memory space.");
    }
    for (MemorySpacePendingAllocations& entry : pending_by_memory_space) {
      if (entry.kind_id == kind_id) {
        return &entry;
      }
    }
    PjRtMemorySpace* memory_space = nullptr;
    for (PjRtMemorySpace* ms : device->memory_spaces()) {
      if (kind_id == ms->kind_id()) {
        memory_space = ms;
        break;
      }
    }
    if (memory_space == nullptr) {
      std::string silly;
      for (PjRtMemorySpace* ms : device->memory_spaces()) {
        absl::StrAppend(&silly, ms->kind_id(), ":", ms->kind(), ",");
      }
      return absl::InternalError(absl::StrCat(
          "No memory space found (kind_id: ", kind_id, ")", silly));
    }
    MemorySpacePendingAllocations entry = {
        .kind_id = kind_id,
        .memory_space = memory_space,
    };
    pending_by_memory_space.push_back(std::move(entry));
    return &pending_by_memory_space.back();
  };

  int64_t total_allocated_bytes = 0;

  for (int i = 0; i < output_leaf_shapes.size(); ++i) {
    std::optional<HloInputOutputAliasConfig::Alias> alias = get_alias(i);
    if (should_allocate_new_buffer(alias)) {
      if (alias.has_value() && alias->must_alias()) {
        return InvalidArgument(
            "An input was configured to be must-alias at compile time but not "
            "donated at runtime: %s",
            alias->ToString());
      }
      const Shape& leaf_shape = output_leaf_shapes[i];
      ABSL_ASSIGN_OR_RETURN(MemorySpacePendingAllocations * pending,
                       find_or_create_pending(output_memory_space_kind_ids[i]));
      ABSL_ASSIGN_OR_RETURN(
          int64_t on_device_bytes,
          GetOnDeviceBytesCount(pending->memory_space, leaf_shape));

      total_allocated_bytes += on_device_bytes;
      pending->output_indices.push_back(i);
      pending->shapes.push_back(&leaf_shape);
      pending->sizes_bytes.push_back(static_cast<size_t>(on_device_bytes));
    } else {
      // a tuple output element alias to input. There are 3 supported cases.
      // Case 1: alias a non-tuple input.
      // Case 2: alias a tuple input leaf while a single tuple PjRtBuffer is
      // passed to PjRtLoadExecutable::Execute.
      // Case 3: alias a tuple input leaf while individual input PjRtBuffer
      // leaves are passed to PjRtLoadExecutable::Execute.
      const ShapeIndex& shape_index = alias->parameter_index;
      size_t parameter_number;
      if (shape_index.empty()) {
        // Case 1: (o, i, {}) alias non-tuple input i
        CHECK_LT(alias->parameter_number, num_input_pjrt_buffers);
        parameter_number = alias->parameter_number;
      } else if (num_input_pjrt_buffers == 1 && shape_index.size() == 1 &&
                 shape_index[0] != 0) {
        // Case 2: (o, 0, {i}) alias a single tuple input's i-th element
        //  where i > 0.
        return Unimplemented("Alias %s not supported: found %d inputs.",
                             alias->ToString(), num_input_pjrt_buffers);
      } else if (shape_index.size() == 1) {
        // Case 3: (o, 0, {i}) alias a single tuple input's i-th element but
        // the input PjRtBuffers have not been tuplized yet
        parameter_number = shape_index[0];
      } else {
        return Unimplemented("Alias %s not supported: found %d inputs.",
                             alias->ToString(), num_input_pjrt_buffers);
      }
      const CommonPjRtBuffer::ScopedHold& input_hold =
          input_device_buffer_holds[parameter_number];
      CHECK(input_hold.ok());
      buffers[i] = input_hold.buffer()->raw_buffer();

      ABSL_RETURN_IF_ERROR(MaybeOverrideUnboundedDynamicOutputShape(
          *this, output_leaf_shapes[i], argument_handles, parameter_number,
          buffers[i], output_memory_space_kind_ids[i], output_device_shape, i,
          output_device_shape_override));
    }
  }

  if (!options.use_output_arena) {
    const absl::string_view region_type =
        tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation()
            .pending_region_type;
    for (const MemorySpacePendingAllocations& pending :
         pending_by_memory_space) {
      tsl::profiler::ScopedMemoryDebugAnnotation anno(
          "dummy", region_type, /*data_type=*/0,
          [&pending](size_t i) -> std::string {
            return i < pending.shapes.size() && pending.shapes[i] != nullptr
                       ? ShapeUtil::HumanStringWithLayout(*pending.shapes[i])
                       : std::string();
          });
      ABSL_ASSIGN_OR_RETURN((absl::InlinedVector<PjRtRawBufferRef, 4> raw_buffers),
                       raw_client()->AllocateRawBuffersForExecute(
                           pending.memory_space->ToCApiPtr(),
                           pending.sizes_bytes, /*retry_on_oom=*/false));
      if (raw_buffers.size() != pending.output_indices.size()) {
        return absl::InternalError(absl::StrFormat(
            "AllocateRawBuffersForExecute returned %d buffers for %d requests",
            raw_buffers.size(), pending.output_indices.size()));
      }
      for (size_t j = 0; j < raw_buffers.size(); ++j) {
        buffers[pending.output_indices[j]] = std::move(raw_buffers[j]);
      }
    }
  } else {
    for (const MemorySpacePendingAllocations& pending :
         pending_by_memory_space) {
      tsl::profiler::TraceMe trace_arena("Arena Allocation");
      ABSL_ASSIGN_OR_RETURN(size_t alignment, GetDeviceAddressAlignment());
      std::vector<PjRtRawBufferInterface::SliceInfo> slices(
          pending.sizes_bytes.size());
      int64_t total_arena_size_in_bytes = 0;
      for (size_t j = 0; j < pending.sizes_bytes.size(); ++j) {
        PjRtRawBufferInterface::SliceInfo slice;
        slice.offset = total_arena_size_in_bytes;
        slice.size = static_cast<int64_t>(pending.sizes_bytes[j]);
        slices[j] = std::move(slice);
        total_arena_size_in_bytes +=
            static_cast<int64_t>(pending.sizes_bytes[j]);

        // Make each sub buffer aligned.
        total_arena_size_in_bytes =
            llvm::alignTo(total_arena_size_in_bytes, alignment);
      }

      ABSL_ASSIGN_OR_RETURN(PjRtRawBufferRef arena_buffer,
                       AllocateRawBufferForExecute(pending.memory_space,
                                                   total_arena_size_in_bytes,
                                                   /*retry_on_oom=*/false));

      tsl::profiler::TraceMe trace_arena_slicing("Arena Slicing");
      ABSL_ASSIGN_OR_RETURN(std::vector<PjRtRawBufferRef> sliced_buffers,
                       arena_buffer->MultiSlice(slices));

      for (size_t j = 0; j < pending.output_indices.size(); ++j) {
        buffers[pending.output_indices[j]] = std::move(sliced_buffers[j]);
      }
    }
  }

  if (VLOG_IS_ON(1)) {
    LOG(INFO)
        << "Total size of new output buffers allocated in this execution: "
        << total_allocated_bytes
        << (options.use_output_arena ? " (using arena)" : "");
  }
  return PreparedOutputBuffers{std::move(buffers),
                               std::move(output_device_shape_override)};
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
CommonPjRtClient::MakeCrossHostReceiveBuffers(
    absl::Span<const Shape> shapes, PjRtDevice* absl_nonnull pjrt_device,
    PjRtCrossHostRecvNotifier notifier) {
  return MakeCrossHostReceiveBuffers(shapes, pjrt_device, std::move(notifier),
                                     /*donated_buffer_refs=*/std::nullopt);
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
CommonPjRtClient::MakeCrossHostReceiveBuffers(
    absl::Span<const Shape> shapes, PjRtDevice* absl_nonnull pjrt_device,
    PjRtCrossHostRecvNotifier notifier,
    std::optional<absl::Span<const PjRtRawBufferRef>> donated_buffer_refs) {
  VLOG(2) << "Making " << shapes.size() << " cross host receive buffers";
  if (shapes.empty()) {
    return InvalidArgument(
        "shapes parameter empty in MakeCrossHostReceiveBuffers");
  }
  if (donated_buffer_refs.has_value() &&
      donated_buffer_refs->size() != shapes.size()) {
    return InvalidArgument(
        "donated_buffer_refs size (%d) must match shapes size (%d) in "
        "MakeCrossHostReceiveBuffers",
        donated_buffer_refs->size(), shapes.size());
  }

  ABSL_ASSIGN_OR_RETURN(auto memory_space, pjrt_device->default_memory_space());

  std::vector<PjRtRawBufferRef> raw_buffers;
  PjRtDeviceEventRefVector transfer_dependency_events;
  std::vector<xla::Shape> dst_shapes;
  raw_buffers.reserve(shapes.size());
  // Reserve one extra for internal use.
  transfer_dependency_events.reserve(shapes.size() + 1);
  dst_shapes.reserve(shapes.size());
  for (int i = 0; i < shapes.size(); ++i) {
    const Shape& shape = shapes[i];
    if (shape.IsTuple()) {
      return InvalidArgument(
          "Tuple shape %s not supported in MakeCrossHostReceiveBuffers",
          ShapeUtil::HumanString(shape));
    }
    ABSL_ASSIGN_OR_RETURN(xla::Shape dst_shape,
                     MakeDefaultShapeForMemorySpace(
                         memory_space, shape,
                         shape.has_layout() ? &shape.layout() : nullptr));
    dst_shapes.push_back(std::move(dst_shape));

    ABSL_ASSIGN_OR_RETURN(int64_t on_device_bytes_count,
                     GetOnDeviceBytesCount(memory_space, dst_shapes.back()));
    PjRtRawBufferRef raw_buffer;
    if (donated_buffer_refs.has_value()) {
      raw_buffer = (*donated_buffer_refs)[i];
      if (IsSwapMemorySpace(raw_buffer->memory_space())) {
        return absl::UnimplementedError(
            "MakeCrossHostReceiveBuffers is not supported for swap memory "
            "space.");
      }
      if (raw_buffer->GetOnDeviceSizeInBytes() != on_device_bytes_count) {
        return InvalidArgument(
            "Donated buffer size %d does not match target buffer size %d",
            raw_buffer->GetOnDeviceSizeInBytes(), on_device_bytes_count);
      }
    }
    if (!raw_buffer) {
      ABSL_ASSIGN_OR_RETURN(raw_buffer,
                       AllocateRawBuffer(memory_space, on_device_bytes_count,
                                         /*retry_on_oom=*/true,
                                         /*allocate_after=*/{}));
    }

    PjRtDeviceEventPtr buffer_av = raw_buffer->GetRawBufferAsyncValue();
    transfer_dependency_events.push_back(buffer_av.CopyRef());
    raw_buffers.push_back(std::move(raw_buffer));
  }

  ABSL_ASSIGN_OR_RETURN(
      PjRtDeviceEventRefVector definition_events,
      CrossHostReceiveBuffersInto(raw_buffers, std::move(notifier),
                                  std::move(transfer_dependency_events)));

  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  buffers.reserve(shapes.size());
  for (int i = 0; i < raw_buffers.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(
        std::unique_ptr<PjRtBuffer> output_buffer,
        DefineBuffer(std::move(dst_shapes[i]), memory_space, raw_buffers[i],
                     {PjRtDeviceEventPtr(definition_events[i]).CopyRef()}));
    buffers.push_back(std::move(output_buffer));
  }
  return buffers;
}

absl::StatusOr<std::optional<std::array<IncarnationId, 2>>>
TransferIncarnations(
    int src_process_index, int dst_process_index,
    const absl::flat_hash_map<TaskId, IncarnationId>& incarnations) {
  if (incarnations.empty()) {
    return std::optional<std::array<IncarnationId, 2>>();
  }
  const auto src_it = incarnations.find(TaskId(src_process_index));
  if (src_it == incarnations.end()) {
    return FailedPrecondition("Incarnation for task %d not found.",
                              src_process_index);
  }
  const auto dst_it = incarnations.find(TaskId(dst_process_index));
  if (dst_it == incarnations.end()) {
    return FailedPrecondition("Incarnation for task %d not found.",
                              dst_process_index);
  }
  return std::optional<std::array<IncarnationId, 2>>(
      std::array<IncarnationId, 2>{src_it->second, dst_it->second});
}

// Send functionality for second cross-host transfers API; wraps
// CrossHostTransferBuffers.
absl::StatusOr<std::vector<Future<>>> CommonPjRtClient::CrossHostSendBuffers(
    absl::Span<PjRtBuffer* const> buffers,
    absl::Span<const GlobalDeviceId> dst_global_device_ids,
    std::vector<CrossHostTransferKey> transfer_keys,
    absl::flat_hash_map<TaskId, IncarnationId> incarnations) {
  // Validate arguments.
  if (dst_global_device_ids.size() != buffers.size() ||
      transfer_keys.size() != buffers.size()) {
    return InvalidArgument(
        "CrossHostSendBuffers: buffers, dst_global_device_ids, and "
        "transfer_keys must have the same length, but got %d, %d, and %d.",
        buffers.size(), dst_global_device_ids.size(), transfer_keys.size());
  }
  for (int i = 0; i < buffers.size(); ++i) {
    if (IsSwapMemorySpace(buffers[i]->memory_space())) {
      return absl::UnimplementedError(
          "CrossHostSendBuffers is not supported for swap memory space.");
    }
    // Each transfer must be between an addressable and a non-addressable
    // device. If both devices are addressable, then both a data transfer and a
    // 'normal' XLA SPMD executable may try to acquire the same GPU clique,
    // causing issues.
    PjRtDevice* src_device = buffers[i]->device();
    if (!src_device->IsAddressable()) {
      return InvalidArgument(
          "CrossHostSendBuffers: buffer %d is on non-addressable device with "
          "global device id %d.",
          i, src_device->global_device_id().value());
    }
    ABSL_ASSIGN_OR_RETURN(PjRtDevice * dst_device,
                     LookupDevice(dst_global_device_ids[i]));
    if (dst_device->IsAddressable()) {
      return InvalidArgument(
          "CrossHostSendBuffers: destination device for buffer %d is "
          "addressable (global device id %d), but cross-host transfers must "
          "be between an addressable and a non-addressable device.",
          i, dst_global_device_ids[i].value());
    }
  }

  // Create futures and promises.
  std::vector<Future<>> futures;
  std::vector<std::shared_ptr<Promise<>>> promises;
  futures.reserve(buffers.size());
  promises.reserve(buffers.size());
  for (int i = 0; i < buffers.size(); ++i) {
    auto [promise, future] = MakePromise<>();
    futures.push_back(std::move(future));
    promises.push_back(std::move(promise).ToShared());
  }

  // Extract the raw buffers and definition events for each of the input send
  // buffers.
  std::vector<PjRtRawBufferRef> raw_buffers;
  raw_buffers.reserve(buffers.size());

  PjRtDeviceEventRefVector transfer_dependencies;
  std::vector<PjRtDeviceEventPromiseRef> usage_event_promises;
  usage_event_promises.reserve(buffers.size());

  absl::Cleanup fail_usage_promises = [&] {
    for (auto& promise : usage_event_promises) {
      promise.SetError(
          absl::InternalError("CrossHostSendBuffers failed mid-loop."));
    }
  };

  for (int i = 0; i < buffers.size(); ++i) {
    PjRtDeviceEventPromiseRef usage_event_promise;
    PjRtDeviceEventRef usage_event;
    ABSL_ASSIGN_OR_RETURN(std::tie(usage_event_promise, usage_event),
                     CreateLinkedEventPromise(
                         buffers[i]->memory_space(),
                         absl::StrFormat("CrossHostSendBuffers buffer %i", i)));
    usage_event_promises.push_back(std::move(usage_event_promise));
    usage_event.AndThen([promise = std::move(promises[i]), usage_event]() {
      CHECK(usage_event.async_value()->IsAvailable());
      if (usage_event.async_value()->IsError()) {
        promise->Set(usage_event.async_value()->GetError());
      } else {
        promise->Set(absl::OkStatus());
      }
    });
    ABSL_RETURN_IF_ERROR(
        absl::down_cast<CommonPjRtBufferImpl*>(buffers[i])
            ->AcquireScopedRawBuffer(
                [&](PjRtRawBufferRef buf_raw_buffer,
                    PjRtDeviceEventRefVector buf_definition_events) mutable
                    -> absl::StatusOr<PjRtDeviceEventRef> {
                  // Note: CrossHostTransferBuffers ensures that
                  // a reference to buf_raw_buffer is retained
                  // for the duration of the transfer.
                  raw_buffers.push_back(std::move(buf_raw_buffer));
                  ConsumeEvents(
                      std::move(buf_definition_events),
                      [&](PjRtDeviceEventRef&& ev) {
                        transfer_dependencies.push_back(std::move(ev));
                      });
                  return PjRtDeviceEventRef(usage_event);
                },
                "CrossHostSendBuffers"));
  }

  // Build the CrossHostTransferSpec for each buffer.
  std::vector<CrossHostTransferSpec> transfer_specs;
  transfer_specs.reserve(buffers.size());
  for (int i = 0; i < buffers.size(); ++i) {
    PjRtDevice* src_device = buffers[i]->device();
    ABSL_ASSIGN_OR_RETURN(PjRtDevice * dst_device,
                     LookupDevice(dst_global_device_ids[i]));
    ABSL_ASSIGN_OR_RETURN(
        (std::optional<std::array<IncarnationId, 2>> transfer_incarnations),
        TransferIncarnations(src_device->process_index(),
                             dst_device->process_index(), incarnations));
    transfer_specs.push_back(CrossHostTransferSpec{
        /*src_global_device_id=*/src_device->global_device_id(),
        dst_global_device_ids[i], std::move(raw_buffers[i]),
        std::move(transfer_incarnations)});
  }
  std::move(fail_usage_promises).Cancel();

  // Schedule sends.
  absl::StatusOr<PjRtDeviceEventRefVector> usage_events_or =
      CrossHostTransferBuffers(std::move(transfer_dependencies),
                               std::move(transfer_specs));
  if (!usage_events_or.ok()) {
    for (auto& promise : usage_event_promises) {
      promise.SetError(usage_events_or.status());
    }
    return usage_events_or.status();
  }
  PjRtDeviceEventRefVector usage_events = std::move(usage_events_or).value();

  int usage_event_index = 0;
  ConsumeEvents(std::move(usage_events), [&](PjRtDeviceEventRef&& ev) {
    usage_event_promises[usage_event_index++].Set(std::move(ev));
  });

  return futures;
}

// Receive functionality for second cross-host transfers API; wraps
// CrossHostTransferBuffers.
absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
CommonPjRtClient::CrossHostReceiveBuffers(
    xla::PjRtDevice* device, absl::Span<const xla::Shape> shapes,
    absl::Span<const GlobalDeviceId> src_global_device_ids,
    std::vector<CrossHostTransferKey> transfer_keys,
    absl::flat_hash_map<TaskId, IncarnationId> incarnations) {
  // Validate arguments.
  if (shapes.empty()) {
    return InvalidArgument("shapes parameter empty in CrossHostReceiveBuffers");
  }
  if (src_global_device_ids.size() != shapes.size() ||
      transfer_keys.size() != shapes.size()) {
    return InvalidArgument(
        "CrossHostReceiveBuffers: shapes, src_global_device_ids, and "
        "transfer_keys must have the same length, but got %d, %d, and %d.",
        shapes.size(), src_global_device_ids.size(), transfer_keys.size());
  }
  // Each transfer must be between an addressable and a non-addressable
  // device. If both devices are addressable, then both a data transfer and a
  // 'normal' XLA SPMD executable may try to acquire the same GPU clique,
  // causing issues.
  if (!device->IsAddressable()) {
    return InvalidArgument(
        "CrossHostReceiveBuffers: destination device is non-addressable "
        "(global device id %d), but cross-host transfers must be between an  "
        "addressable and a non-addressable device.",
        device->global_device_id().value());
  }
  for (int i = 0; i < src_global_device_ids.size(); ++i) {
    ABSL_ASSIGN_OR_RETURN(PjRtDevice * src_device,
                     LookupDevice(src_global_device_ids[i]));
    if (src_device->IsAddressable()) {
      return InvalidArgument(
          "CrossHostReceiveBuffers: source device for buffer %d is addressable "
          "(global device id %d), but cross-host transfers must be between an "
          "addressable and a non-addressable device.",
          i, src_global_device_ids[i].value());
    }
  }

  tsl::profiler::TraceMe trace([&] {
    return tsl::profiler::TraceMeEncode(
        absl::StrFormat("[%v] CommonPjRtClient::CrossHostReceiveBuffers",
                        device->local_device_id()),
        {{"num_shapes", shapes.size()}});
  });

  // Create a single definition event for all receive buffers.
  ABSL_ASSIGN_OR_RETURN(PjRtMemorySpace * memory_space,
                   device->default_memory_space());
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventRef definition_event;
  ABSL_ASSIGN_OR_RETURN(
      std::tie(definition_event_promise, definition_event),
      CreateLinkedEventPromise(memory_space,
                               absl::StrFormat("CrossHostReceiveBuffers")));

  absl::Cleanup fail_definition = [&] {
    definition_event_promise.SetError(
        absl::UnknownError("Failed to create cross-host receive buffers."));
  };

  // Build output receive buffers, collect their allocation events, and form
  // their transfer specs.
  PjRtDeviceEventRefVector allocation_events;
  std::vector<CrossHostTransferSpec> transfer_specs;
  transfer_specs.reserve(shapes.size());
  std::vector<std::unique_ptr<PjRtBuffer>> buffers;
  buffers.reserve(shapes.size());

  for (int i = 0; i < shapes.size(); ++i) {
    // Allocate the raw buffer and define its owning PjRtBuffer.
    ABSL_ASSIGN_OR_RETURN(
        Shape on_device_shape,
        MakeDefaultShapeForMemorySpace(
            memory_space, shapes[i],
            shapes[i].has_layout() ? &shapes[i].layout() : nullptr));
    ABSL_ASSIGN_OR_RETURN(size_t on_device_bytes_count,
                     GetOnDeviceBytesCount(memory_space, on_device_shape));
    ABSL_ASSIGN_OR_RETURN(PjRtRawBufferRef raw_buffer,
                     AllocateRawBuffer(memory_space, on_device_bytes_count,
                                       /*retry_on_oom=*/true,
                                       /*allocate_after=*/{}));
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<PjRtBuffer> buffer,
                     DefineBuffer(std::move(on_device_shape), memory_space,
                                  raw_buffer, {definition_event}));

    // Store a ref to the allocation event as a transfer dependency so that
    // the receive waits for the buffer allocation to complete.
    ABSL_ASSIGN_OR_RETURN(PjRtDeviceEventRef allocation_event,
                     raw_buffer->MakeAllocationReadyEvent());
    allocation_events.push_back(std::move(allocation_event));
    ABSL_ASSIGN_OR_RETURN(PjRtDevice * src_device,
                     LookupDevice(src_global_device_ids[i]));
    ABSL_ASSIGN_OR_RETURN(
        (std::optional<std::array<IncarnationId, 2>> transfer_incarnations),
        TransferIncarnations(src_device->process_index(),
                             device->process_index(), incarnations));
    transfer_specs.push_back(CrossHostTransferSpec{
        src_global_device_ids[i], device->global_device_id(),
        std::move(raw_buffer), std::move(transfer_incarnations)});
    buffers.push_back(std::move(buffer));
  }
  std::move(fail_definition).Cancel();

  // Schedule receives.
  absl::StatusOr<PjRtDeviceEventRefVector> definition_events_or =
      CrossHostTransferBuffers(std::move(allocation_events),
                               std::move(transfer_specs));
  if (!definition_events_or.ok()) {
    definition_event_promise.SetError(definition_events_or.status());
    return definition_events_or.status();
  }
  PjRtDeviceEventRefVector definition_events =
      std::move(definition_events_or).value();

  // Populate definition event. We use definition_events[0] because all
  // transfers scheduled by CrossHostReceiveBuffers receive data into the same
  // device (the 'device' given as input to this function), and because
  // CrossHostTransferBuffers will only assign different definition events for
  // transfers into different devices.
  bool definition_event_set = false;
  ConsumeEvents(std::move(definition_events), [&](PjRtDeviceEventRef&& ev) {
    if (!definition_event_set) {
      definition_event_promise.Set(std::move(ev));
      definition_event_set = true;
    }
  });

  return buffers;
}

static std::unique_ptr<PjRtBuffer> CreateOutputLeafBuffer(
    std::shared_ptr<const Shape> output_leaf_shape,
    PjRtDeviceEventRef definition_event, CommonPjRtClient* client,
    PjRtDevice* device, PjRtRawBufferRef leaf_buffer, int kind_id) {
  PjRtMemorySpace* memory_space = nullptr;
  if (leaf_buffer) {
    memory_space = leaf_buffer->memory_space();
  } else {
    for (PjRtMemorySpace* ms : device->memory_spaces()) {
      if (kind_id == ms->kind_id()) {
        memory_space = ms;
        break;
      }
    }
    CHECK(memory_space) << "No memory space found for device: "
                        << device->DebugString() << " kind: " << kind_id;
  }
  auto buffer_or = client->DefineBuffer(std::move(output_leaf_shape),
                                        memory_space, std::move(leaf_buffer),
                                        {std::move(definition_event)});
  CHECK_OK(buffer_or);
  return *std::move(buffer_or);
}

std::vector<std::unique_ptr<PjRtBuffer>> CommonPjRtClient::CreateOutputs(
    const std::shared_ptr<const Shape>& output_device_shape,
    const PjRtRawLoadedExecutable::RawExecuteResult& execute_result,
    PjRtDevice* device, absl::Span<const int> output_memory_space_kind_ids,
    absl::InlinedVector<PjRtRawBufferRef, 4> output_leaf_buffers,
    bool is_predetermined_error) {
  tsl::profiler::TraceMe t1("CommonPjRtClient::CreateOutputs");
  std::vector<std::unique_ptr<PjRtBuffer>> res;
  if (output_device_shape->IsTuple()) {
    const auto& tuple_shapes = output_device_shape->tuple_shapes();
    res.reserve(tuple_shapes.size());
    auto get_buffer = [&](int i) {
      return i < output_leaf_buffers.size() ? std::move(output_leaf_buffers[i])
                                            : PjRtRawBufferRef();
    };
    for (int i = 0; i < tuple_shapes.size(); ++i) {
      // Share sub-shape from the parent shape's tuple_shapes.
      auto leaf_shape =
          std::shared_ptr<const Shape>(output_device_shape, &tuple_shapes[i]);
      res.push_back(CreateOutputLeafBuffer(
          std::move(leaf_shape), execute_result.definition_event(i), this,
          device, get_buffer(i), output_memory_space_kind_ids[i]));
    }
  } else if (!output_device_shape->IsTuple() &&
             output_leaf_buffers.size() == 1) {
    // Share the shape directly from the executable.
    res.push_back(CreateOutputLeafBuffer(
        output_device_shape, execute_result.definition_event(0), this, device,
        std::move(output_leaf_buffers[0]), output_memory_space_kind_ids[0]));
  } else {
    CHECK(is_predetermined_error)
        << "Nontuple results must have a single result buffer.";
    res.push_back(CreateOutputLeafBuffer(
        output_device_shape, execute_result.definition_event(0), this, device,
        {}, output_memory_space_kind_ids[0]));
  }
  return res;
}

namespace {

class MajorToMinorCopyToDeviceStream : public CopyToDeviceStream {
 public:
  MajorToMinorCopyToDeviceStream(
      PjRtHostMemoryForDeviceManager* host_memory_for_device_manager,
      Shape host_shape, Shape device_shape,
      std::unique_ptr<CopyToDeviceStream> raw_stream)
      : CopyToDeviceStream(raw_stream->total_bytes(),
                           raw_stream->granule_size_in_bytes()),
        host_memory_for_device_manager_(host_memory_for_device_manager),
        host_shape_(std::move(host_shape)),
        device_shape_(std::move(device_shape)),
        raw_stream_(std::move(raw_stream)) {}

  tsl::Future<void> AddChunk(PjRtChunk chunk) override {
    absl::MutexLock lock(mu_);
    CHECK_EQ(current_bytes_, 0);
    auto statusor_linearized = host_memory_for_device_manager_->ToDeviceLayout(
        chunk.data(), chunk.size(), host_shape_, device_shape_);
    chunk = std::move(statusor_linearized.value());
    CHECK_EQ(current_bytes_ + chunk.size(), total_bytes_)
        << "CopyToDeviceStream does not support "
           "use_major_to_minor_data_layout_for_callbacks=true with chunked "
           "receives";
    auto future = raw_stream_->AddChunk(std::move(chunk));
    current_bytes_ = raw_stream_->current_bytes();
    return future;
  }

 private:
  PjRtHostMemoryForDeviceManager* host_memory_for_device_manager_;
  Shape host_shape_;
  Shape device_shape_;
  std::unique_ptr<CopyToDeviceStream> raw_stream_;
};

SendCallback WrapSendCallbackForMajorToMinorLayout(
    const SendCallback& send_callback,
    PjRtHostMemoryForDeviceManager* host_memory_for_device_manager) {
  return SendCallback{
      .channel_id = send_callback.channel_id,
      .callback =
          [callback = send_callback.callback, host_memory_for_device_manager](
              const PjRtTransferMetadata& transfer_metadata, PjRtChunk chunk,
              size_t total_size_in_bytes, bool done) -> absl::Status {
        CHECK(done)
            << "use_major_to_minor_data_layout_for_callbacks=true doesn't "
               "support chunked sends.";
        Shape host_shape =
            ShapeUtil::MakeShape(transfer_metadata.device_shape.element_type(),
                                 transfer_metadata.device_shape.dimensions());
        auto delinearized =
            PjRtChunk::AllocateDefault(ShapeUtil::ByteSizeOf(host_shape));
        CHECK_OK(host_memory_for_device_manager->ToHostLayout(
            chunk.data(), chunk.size(), transfer_metadata.device_shape,
            delinearized.data(), delinearized.size(), host_shape));
        chunk = std::move(delinearized);
        total_size_in_bytes = chunk.size();
        return callback(transfer_metadata, std::move(chunk),
                        total_size_in_bytes, done);
      }};
}

RecvCallback WrapRecvCallbackForMajorToMinorLayout(
    const RecvCallback& recv_callback,
    PjRtHostMemoryForDeviceManager* host_memory_for_device_manager) {
  return RecvCallback{
      .channel_id = recv_callback.channel_id,
      .callback = [callback = recv_callback.callback,
                   host_memory_for_device_manager](
                      const PjRtTransferMetadata& transfer_metadata,
                      std::unique_ptr<CopyToDeviceStream> stream) {
        Shape host_shape =
            ShapeUtil::MakeShape(transfer_metadata.device_shape.element_type(),
                                 transfer_metadata.device_shape.dimensions());
        stream = std::make_unique<MajorToMinorCopyToDeviceStream>(
            host_memory_for_device_manager, std::move(host_shape),
            transfer_metadata.device_shape, std::move(stream));
        callback(transfer_metadata, std::move(stream));
      }};
}

}  // namespace

absl::Status CommonPjRtLoadedExecutable::ExecutePrepare(
    ExecuteLaunchArgs& launch_args,
    absl::Span<PjRtBuffer* const> argument_handles, xla::RunId run_id,
    int replica, int partition, const ExecuteOptions& options,
    size_t host_callback_idx, PjRtDevice* device, int attempt) const {
  tsl::profiler::TraceMe traceme("CommonPjRtLoadedExecutable::ExecutePrepare");
  CHECK(device != nullptr);
  CHECK_EQ(device->process_index(), client()->process_index());
  // Fill in device to launch_args so it will be present even if ExecutePrepare
  // fails with OOM.
  launch_args.device = device;
  DeviceAndAssignment device_and_assign;
  if (absl::StatusOr<PjRtMemorySpace*> default_memory_space =
          device->default_memory_space();
      default_memory_space.ok()) {
    device_and_assign.default_memory_space =
        (*default_memory_space)->ToCApiPtr();
  }
  device_and_assign.local_device_id = device->local_device_id();
  device_and_assign.global_device_id = device->global_device_id();
  device_and_assign.process_index = device->process_index();
  if (options.multi_slice_config != nullptr) {
    device_and_assign.slice_id = options.multi_slice_config->SliceId();
  }
  device_and_assign.replica = replica;
  device_and_assign.partition = partition;

  // Execute takes `extra_deps` and waits for those to be
  // fulfilled before executing the program and returning an available
  // `execute_event` signaling that the program execution is complete. To avoid
  // clobbering inputs, we must ensure that
  //   `extra_deps` = inputs' definition events + donated inputs' usage events.
  // This also ensures that the returned `execute_event` dominates all inputs'
  // events, and thus output buffer only need to contain `execute_event` as the
  // single definition event.
  launch_args.extra_deps.reserve(argument_handles.size());
  launch_args.control_deps.reserve(argument_handles.size());

  bool is_error = false;
  ABSL_RETURN_IF_ERROR(CommonPjRtClient::PrepareArguments(
      options, argument_handles, ParametersThatMayBeDonated(),
      launch_args.extra_deps, launch_args.control_deps,
      launch_args.input_buffers, launch_args.device_buffers, device, replica,
      partition, parameter_device_shapes_, is_error,
      client()->allow_fallback_for_donation()));

  absl::InlinedVector<PjRtRawBufferRef, 4> output_leaf_buffers;
  if (!is_error || !client()->supports_predetermined_error()) {
    // Allocate output with input reuse. Any allocation errors are returned
    // immediately. Derived classes may use custom logic for allocation.
    ABSL_ASSIGN_OR_RETURN(CommonPjRtClient::PreparedOutputBuffers prepared,
                     client()->AllocateOutputBuffersWithInputReuse(
                         *output_device_shape_, launch_args.device_buffers,
                         argument_handles, input_output_alias_config(), device,
                         output_memory_space_kind_ids_, options));
    output_leaf_buffers = std::move(prepared.buffers);
    launch_args.output_device_shape_override =
        std::move(prepared.output_device_shape_override);
    VLOG(3) << "Created output buffer: " << output_device_shape_->ToString();

    ABSL_RETURN_IF_ERROR(CheckBufferCompatibilities(
        options, launch_args.input_buffers, argument_handles));
  }

  const ExecuteOptions* effective_options = &options;
  if (IsTpuId(client()->platform_id()) &&
      options.use_major_to_minor_data_layout_for_callbacks &&
      (!options.send_callbacks.empty() || !options.recv_callbacks.empty())) {
    PjRtHostMemoryForDeviceManager* host_memory_for_device_manager =
        client()->GetPjRtHostMemoryForDeviceManager();
    launch_args.options_override = std::make_unique<ExecuteOptionsOverride>();
    launch_args.options_override->send_callbacks.resize(
        options.send_callbacks.size());
    for (size_t i = 0; i < options.send_callbacks.size(); ++i) {
      launch_args.options_override->send_callbacks[i].reserve(
          options.send_callbacks[i].size());
      for (const SendCallback& send_callback : options.send_callbacks[i]) {
        launch_args.options_override->send_callbacks[i].push_back(
            WrapSendCallbackForMajorToMinorLayout(
                send_callback, host_memory_for_device_manager));
      }
    }
    launch_args.options_override->recv_callbacks.resize(
        options.recv_callbacks.size());
    for (size_t i = 0; i < options.recv_callbacks.size(); ++i) {
      launch_args.options_override->recv_callbacks[i].reserve(
          options.recv_callbacks[i].size());
      for (const RecvCallback& recv_callback : options.recv_callbacks[i]) {
        launch_args.options_override->recv_callbacks[i].push_back(
            WrapRecvCallbackForMajorToMinorLayout(
                recv_callback, host_memory_for_device_manager));
      }
    }
    launch_args.options_override->options = options;
    launch_args.options_override->options.send_callbacks =
        launch_args.options_override->send_callbacks;
    launch_args.options_override->options.recv_callbacks =
        launch_args.options_override->recv_callbacks;
    launch_args.options_override->options
        .use_major_to_minor_data_layout_for_callbacks = false;
    effective_options = &launch_args.options_override->options;
  }

  ABSL_ASSIGN_OR_RETURN(
      launch_args.executable,
      LoadRawExecutable(*effective_options, host_callback_idx, run_id,
                        std::move(device_and_assign), attempt));
  launch_args.options = effective_options;
  launch_args.is_predetermined_error = is_error;
  launch_args.output_leaf_buffers = std::move(output_leaf_buffers);
  return absl::OkStatus();
}

absl::Span<int const> CommonPjRtLoadedExecutable::ParametersThatMayBeDonated()
    const {
  return parameters_that_may_be_donated_;
}

namespace {

bool ArePrefixDynamicParameterLayoutsCompatible(const Shape& expected_shape,
                                                const Shape& actual_shape) {
  if (!expected_shape.IsArray() || !actual_shape.IsArray() ||
      expected_shape.dimensions().size() != actual_shape.dimensions().size()) {
    return false;
  }
  if (expected_shape.has_layout() != actual_shape.has_layout()) {
    return false;
  }
  if (!expected_shape.has_layout()) {
    return true;
  }
  const Layout& expected_layout = expected_shape.layout();
  const Layout& actual_layout = actual_shape.layout();
  const int64_t expected_prefix =
      expected_layout.dynamic_shape_metadata_prefix_bytes();
  const int64_t actual_prefix =
      actual_layout.dynamic_shape_metadata_prefix_bytes();
  if (expected_prefix == actual_prefix) {
    return Layout::Equal().IgnoreTiles()(expected_layout, actual_layout);
  }
  // Static buffers are not sliced by `PrepareArguments`, so only unprefixed
  // static buffers (`M(0)`) may feed prefixed dynamic parameters. Prefixed
  // dynamic buffers may feed unprefixed parameters (`M(0)`, e.g.
  // `PadRealToStatic`) because `PrepareArguments` strips the prefix.
  const bool prefix_compatible =
      actual_shape.is_static() ? (actual_prefix == 0) : (expected_prefix == 0);
  if (!prefix_compatible) {
    return false;
  }
  // Normalize the prefix on a local copy so `Layout::Equal` compares all other
  // layout fields regardless of whether it checks prefix bytes.
  Layout normalized_actual_layout = actual_layout;
  normalized_actual_layout.set_dynamic_shape_metadata_prefix_bytes(
      expected_prefix);
  return Layout::Equal().IgnoreTiles()(expected_layout,
                                       normalized_actual_layout);
}

}  // namespace

absl::Status CommonPjRtLoadedExecutable::CheckBufferCompatibilities(
    const ExecuteOptions& options,
    absl::Span<const PjRtRawBufferRef> input_buffers,
    absl::Span<PjRtBuffer* const> argument_handles) const {
  tsl::profiler::TraceMe traceme(
      "CommonPjRtLoadedExecutable::CheckBufferCompatibilities");
  if (input_buffers.size() != input_buffer_sizes_in_bytes_.size()) {
    return InvalidArgument(
        "Execution supplied %lld buffers but compiled program expected %lld "
        "buffers",
        input_buffers.size(), input_buffer_sizes_in_bytes_.size());
  }
  const CommonPjRtClient* common_client = this->client();

  for (int i = 0; i < input_buffers.size(); ++i) {
    const auto& expected_shape = parameter_device_shapes_[i];
    const auto& actual_shape = argument_handles[i]->on_device_shape();

    PjRtDynamicShapeKind ds_kind = common_client->GetDynamicShapeKind(
        argument_handles[i]->memory_space()->kind_id());

    bool expected_shape_dynamic = !expected_shape.is_static();
    if (expected_shape_dynamic && ds_kind == PjRtDynamicShapeKind::kPrefix) {
      // Both shapes dynamic of kPrefix kind.
      // Element type check
      if (expected_shape.element_type() != actual_shape.element_type()) {
        return error::RuntimeProgramInputMismatch(
            "Executable(%s) expected parameter %d to have element type %s but "
            "got buffer with element type %s",
            name(), i, PrimitiveType_Name(expected_shape.element_type()),
            PrimitiveType_Name(actual_shape.element_type()));
      }
      // Rank check
      if (expected_shape.dimensions().size() !=
          actual_shape.dimensions().size()) {
        return error::RuntimeProgramInputMismatch(
            "Executable(%s) expected parameter %d to have rank %d but "
            "got buffer with rank %d",
            name(), i, expected_shape.dimensions().size(),
            actual_shape.dimensions().size());
      }
      // Layout check
      if (!ArePrefixDynamicParameterLayoutsCompatible(expected_shape,
                                                      actual_shape)) {
        auto format_layout = [](const Shape& shape) {
          return shape.has_layout() ? shape.layout().ToString() : "<no layout>";
        };
        return error::RuntimeProgramInputMismatch(
            "Executable(%s) expected parameter %d to have layout %s but "
            "got buffer with layout %s",
            name(), i, format_layout(expected_shape),
            format_layout(actual_shape));
      }
      // Bounds check
      bool needs_runtime_bounds_check = false;
      for (int d = 0; d < expected_shape.dimensions().size(); ++d) {
        int64_t expected_dim = expected_shape.dimensions(d);
        int64_t actual_dim = actual_shape.dimensions(d);
        bool expected_dim_is_static = expected_shape.is_static_dimension(d);
        bool actual_dim_is_static = actual_shape.is_static_dimension(d);
        if (actual_dim_is_static && expected_dim_is_static &&
            actual_dim != expected_dim) {
          // If both dimensions are static, the actual and expected dimensions
          // must match.
          return error::RuntimeProgramInputMismatch(
              "Executable(%s) expected parameter %d dimension %d static "
              "size %lld, but got buffer with size %lld",
              name(), i, d, expected_dim, actual_dim);
        }
        if (actual_dim_is_static &&
            expected_shape.is_bounded_dynamic_dimension(d) &&
            actual_dim > expected_dim) {
          // If actual dimension is static and expected dimension is bounded
          // dynamic, the actual dimension must be less than or equal to the
          // bounded dimension.
          return error::RuntimeProgramInputMismatch(
              "Executable(%s) expected parameter %d dimension %d runtime "
              "size <= %lld, but got buffer with size %lld",
              name(), i, d, expected_dim, actual_dim);
        }
        if (!actual_dim_is_static &&
            expected_shape.is_bounded_dynamic_dimension(d) &&
            actual_dim > expected_dim) {
          // If expected dimension is bounded dynamic and actual dimension is
          // dynamic, we need to check the size at runtime if bounded dimension
          // of actual exceeds the bounded dimension of expected.
          needs_runtime_bounds_check = true;
        }
      }
      // When we compile a module that feeds into PadRealToStatic (converts
      // dynamic shape into static shape), the
      // dynamic_shape_metadata_prefix_bytes gets overwritten to 0. A dynamic
      // shape whose prefix bytes are zero requires the framework to keep track
      // of and enforce the expected shape constraints.
      const bool dynamic_shape_checks_are_external =
          !expected_shape.has_layout() ||
          expected_shape.layout().dynamic_shape_metadata_prefix_bytes() == 0;
      if (needs_runtime_bounds_check && !dynamic_shape_checks_are_external) {
        ABSL_ASSIGN_OR_RETURN(Shape actual_logical_shape,
                         argument_handles[i]->logical_on_device_shape());
        for (int d = 0; d < expected_shape.dimensions().size(); ++d) {
          if (!expected_shape.is_bounded_dynamic_dimension(d)) {
            continue;
          }
          int64_t expected_dim = expected_shape.dimensions(d);
          int64_t actual_logical_dim = actual_logical_shape.dimensions(d);
          if (actual_logical_dim > expected_dim) {
            return error::RuntimeProgramInputMismatch(
                "Executable(%s) expected parameter %d dimension %d runtime "
                "size <= %lld, but got buffer with size %lld",
                name(), i, d, expected_dim, actual_logical_dim);
          }
        }
      }
    } else {
      size_t buffer_size = input_buffers[i]->GetOnDeviceSizeInBytes();
      if (input_buffer_sizes_in_bytes_[i] != buffer_size) {
        return error::RuntimeProgramInputMismatch(
            "Executable(%s) expected parameter %d of size %lld (%s) but got "
            "buffer with incompatible size %lld (%s)",
            name(), i, input_buffer_sizes_in_bytes_[i],
            expected_shape.ToString(true), buffer_size,
            actual_shape.ToString(true));
      }
    }

    if (!parameter_memory_space_kind_ids_.empty()) {
      if (argument_handles[i]->memory_space()->kind_id() !=
          parameter_memory_space_kind_ids_[i]) {
        return error::RuntimeProgramInputMismatch(
            "Executable(%s) got a parameter buffer for parameter %d in an "
            "unexpected memory space '%s'",
            name(), i, argument_handles[i]->memory_space()->kind());
      }
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<PjRtLoadedExecutable::Result>
CommonPjRtLoadedExecutable::ExecuteLaunch(
    ExecuteLaunchArgs& launch_args, bool fill_future,
    std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos)
    const {
  if (execute_launch_hook_) {
    execute_launch_hook_(launch_args.device);
  }
  auto results = std::move(*launch_args.executable)
                     .Execute(*launch_args.options, launch_args.input_buffers,
                              launch_args.output_leaf_buffers,
                              std::move(launch_args.extra_deps),
                              std::move(launch_args.control_deps),
                              launch_args.is_predetermined_error, fill_future);
  if (launch_args.options_override != nullptr &&
      results.primary_execute_event) {
    results.primary_execute_event.AndThen(
        [options_override = std::move(launch_args.options_override)]() {});
  }
  {
    tsl::profiler::TraceMe t3("Handle input event recording");
    // Handle input event recording.
    if (donated_buffer_infos != nullptr) {
      donated_buffer_infos->resize(launch_args.device_buffers.size());
    }
    absl::Span<int const> donated_params = ParametersThatMayBeDonated();
    auto donate_it = donated_params.begin();
    for (int i = 0; i < launch_args.device_buffers.size(); ++i) {
      const bool donated_param =
          donate_it != donated_params.end() && *donate_it == i;
      if (donated_param) {
        ++donate_it;
      }
      CommonPjRtBuffer::ScopedHold& b = launch_args.device_buffers[i];
      if (!b.ok()) {
        // Skip uninitialized holds used as placeholders for undonatable
        // buffers.
        continue;
      }
      if (b.type() == CommonPjRtBuffer::ScopedHold::kUsage) {
        b.ConvertUsageHold(results.primary_execute_event);
        if (donated_param &&
            !launch_args.options->non_donatable_input_indices.contains(i)) {
          b.parent()->Delete();
        }
      } else {
        CHECK(b.type() == CommonPjRtBuffer::ScopedHold::kDonation);
        if (donated_buffer_infos != nullptr) {
          (*donated_buffer_infos)[i] = b.ConfirmDonationReturningBufferInfo();
        } else {
          b.ConfirmDonation();
        }
      }
    }
  }

  ABSL_RETURN_IF_ERROR(results.inline_status);

  std::shared_ptr<const Shape> output_device_shape = output_device_shape_;
  if (launch_args.output_device_shape_override.has_value()) {
    output_device_shape = std::make_shared<const Shape>(
        std::move(*launch_args.output_device_shape_override));
  }

  auto outputs = client()->CreateOutputs(
      output_device_shape, results, launch_args.device,
      output_memory_space_kind_ids_, std::move(launch_args.output_leaf_buffers),
      launch_args.is_predetermined_error);

  return PjRtLoadedExecutable::Result({/*future=*/std::move(results.future),
                                       /*buffers=*/std::move(outputs)});
}

absl::Status CommonPjRtLoadedExecutable::ExecutePrepareWithOomRetries(
    std::optional<ExecuteLaunchArgs>& launch_args,
    absl::Span<PjRtBuffer* const> argument_handles, xla::RunId run_id,
    int replica, int partition, const ExecuteOptions& options,
    size_t host_callback_idx, PjRtDevice* device) const {
  absl::Status prepare_status;
  int attempts = 0;
  while (true) {
    launch_args.emplace();
    prepare_status =
        ExecutePrepare(*launch_args, argument_handles, run_id, replica,
                       partition, options, host_callback_idx, device, attempts);
    ++attempts;
    if (!absl::IsResourceExhausted(prepare_status)) {
      break;
    }
    if (!client()->ShouldRetryOnOom(attempts, launch_args->device,
                                    load_state_.get(), prepare_status)) {
      break;
    }
  }
  if (!prepare_status.ok()) {
    LOG(ERROR) << "ExecutePrepareWithOomRetries failed: " << prepare_status;
  }
  return prepare_status;
}

static absl::Status ValidateHostTransferCallbacks(
    absl::Span<const std::vector<SendCallback>> send_callbacks,
    absl::Span<const std::vector<RecvCallback>> recv_callbacks,
    size_t num_devices) {
  if (!send_callbacks.empty() && send_callbacks.size() != num_devices) {
    return InvalidArgument(
        "The number of send callback vectors does not match the number of "
        "devices");
  }
  if (!recv_callbacks.empty() && recv_callbacks.size() != num_devices) {
    return InvalidArgument(
        "The number of recv callback vectors does not match the number of "
        "devices");
  }
  return absl::OkStatus();
}

namespace {

void WriteHloSnapshotFile(
    const HloModule& module, RunId run_id, const HloSnapshot& hlo_snapshot,
    const DebugOptions* absl_nullable debug_options_override) {
  DumpToFileInDir(module, "", absl::StrCat("snapshot.", run_id.ToInt(), ".pb"),
                  hlo_snapshot.SerializeAsString(), debug_options_override);
}

// Captures `module` and `arguments` into an `HloSnapshot` and writes it to
// `<module>.snapshot.<run_id>.pb` with `result` unset so inputs remain
// available if execution crashes. Wraps flattened leaf arguments into a single
// tuple literal when the entry computation takes a single tuple parameter.
// Returns `std::nullopt` if any argument literal cannot be read.
std::optional<HloSnapshot> DumpHloSnapshotInputs(
    const HloModule& module, RunId run_id,
    absl::Span<PjRtBuffer* const> arguments,
    const DebugOptions* absl_nullable debug_options_override) {
  HloSnapshot hlo_snapshot;
  *hlo_snapshot.mutable_hlo()->mutable_hlo_module() = module.ToProto();

  const bool is_tupled_arguments =
      module.entry_computation() != nullptr &&
      module.entry_computation()->num_parameters() == 1 &&
      module.entry_computation()->parameter_instruction(0)->shape().IsTuple();
  std::vector<Literal> argument_literals;
  if (is_tupled_arguments) {
    argument_literals.reserve(arguments.size());
  }
  for (PjRtBuffer* argument : arguments) {
    if (argument == nullptr) {
      LOG(ERROR) << "Cannot dump null argument buffer in HLO snapshot.";
      return std::nullopt;
    }
    absl::StatusOr<std::shared_ptr<Literal>> literal =
        argument->ToLiteral().Await();
    if (!literal.ok()) {
      LOG(ERROR) << "Failed to get literal for argument: " << literal.status();
      return std::nullopt;
    }
    if (is_tupled_arguments) {
      argument_literals.push_back(std::move(**literal));
    } else {
      *hlo_snapshot.add_arguments() = (*literal)->ToProto();
    }
  }
  if (is_tupled_arguments) {
    *hlo_snapshot.add_arguments() =
        LiteralUtil::MakeTupleOwned(std::move(argument_literals)).ToProto();
  }

  WriteHloSnapshotFile(module, run_id, hlo_snapshot, debug_options_override);
  return hlo_snapshot;
}

// Populates `result` in `hlo_snapshot` from `results` and overwrites
// `<module>.snapshot.<run_id>.pb`.
void DumpHloSnapshotOutputs(
    const HloModule& module, RunId run_id, HloSnapshot hlo_snapshot,
    absl::Span<const std::unique_ptr<PjRtBuffer>> results,
    const DebugOptions* absl_nullable debug_options_override) {
  if (module.result_shape().IsTuple()) {
    std::vector<Literal> result_literals;
    result_literals.reserve(results.size());
    for (const std::unique_ptr<PjRtBuffer>& result : results) {
      if (result == nullptr) {
        LOG(ERROR) << "Cannot dump null result buffer in HLO snapshot.";
        return;
      }
      absl::StatusOr<std::shared_ptr<Literal>> literal =
          result->ToLiteral().Await();
      if (!literal.ok()) {
        LOG(ERROR) << "Failed to get literal for result: " << literal.status();
        return;
      }
      result_literals.push_back(std::move(**literal));
    }
    *hlo_snapshot.mutable_result() =
        LiteralUtil::MakeTupleOwned(std::move(result_literals)).ToProto();
  } else {
    if (results.size() != 1 || results[0] == nullptr) {
      LOG(ERROR) << "Expected 1 non-null result buffer for non-tuple result "
                    "shape "
                 << module.result_shape().ToString() << ", got "
                 << results.size();
      return;
    }
    absl::StatusOr<std::shared_ptr<Literal>> literal =
        results[0]->ToLiteral().Await();
    if (!literal.ok()) {
      LOG(ERROR) << "Failed to get literal for result: " << literal.status();
      return;
    }
    *hlo_snapshot.mutable_result() = (*literal)->ToProto();
  }

  WriteHloSnapshotFile(module, run_id, hlo_snapshot, debug_options_override);
}

}  // namespace

absl::StatusOr<PjRtLoadedExecutable::Result>
CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice(
    absl::Span<PjRtBuffer* const> argument_handles, xla::RunId run_id,
    int replica, int partition, const ExecuteOptions& options, bool fill_future,
    PjRtDevice* device,
    std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos)
    const {
  tsl::profiler::TraceMe traceme(
      "CommonPjRtLoadedExecutable::ExecuteHelperOnSingleDevice");
  // Dump optimized-module HLO snapshots across single-device entry points
  // (Execute, ExecuteSharded*, ExecutePortable*) on CPU, GPU, and TPU. Gating
  // on 1 replica and 1 partition avoids deadlocking multi-device ExecuteSharded
  // loops or racing across hosts in 1-device-per-host SPMD runs.
  std::shared_ptr<HloModule> snapshot_hlo_module;
  std::optional<HloSnapshot> hlo_snapshot;
  if (dump_hlo_snapshots_ && (device_assignment_ == nullptr ||
                              (device_assignment_->replica_count() == 1 &&
                               device_assignment_->computation_count() == 1))) {
    tsl::BlockUntilReady(executable_);
    if (!executable_.IsError() && executable_.get().num_replicas() == 1 &&
        executable_.get().num_partitions() == 1) {
      absl::StatusOr<std::shared_ptr<HloModule>> hlo_module =
          executable_.get().GetHloModule();
      if (hlo_module.ok() && *hlo_module != nullptr) {
        const DebugOptions& debug_options =
            snapshot_debug_options_ != nullptr
                ? *snapshot_debug_options_
                : (*hlo_module)->config().debug_options();
        if (debug_options.xla_enable_dumping() &&
            debug_options.xla_dump_hlo_snapshots() &&
            DumpingEnabledForHloModule((*hlo_module)->name(), debug_options)) {
          snapshot_hlo_module = *std::move(hlo_module);
          // Dump once before running (and before input donation), in case
          // there's a crash.
          hlo_snapshot = DumpHloSnapshotInputs(*snapshot_hlo_module, run_id,
                                               argument_handles,
                                               snapshot_debug_options_.get());
        }
      }
    }
  }
  std::optional<ExecuteLaunchArgs> launch_args;
  ABSL_RETURN_IF_ERROR(ExecutePrepareWithOomRetries(
      launch_args, argument_handles, run_id, replica, partition, options,
      /*host_callback_idx=*/0, device));
  ABSL_ASSIGN_OR_RETURN(
      PjRtLoadedExecutable::Result result,
      ExecuteLaunch(*launch_args, fill_future, donated_buffer_infos));
  if (hlo_snapshot.has_value() && snapshot_hlo_module != nullptr) {
    DumpHloSnapshotOutputs(*snapshot_hlo_module, run_id,
                           *std::move(hlo_snapshot), result.buffers,
                           snapshot_debug_options_.get());
  }
  return result;
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
CommonPjRtLoadedExecutable::ExecuteSharded(
    absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
    const ExecuteOptions& options,
    std::optional<tsl::Future<void>>& returned_future, bool fill_future) const {
  return ExecuteShardedImpl(argument_handles, device, options, returned_future,
                            fill_future, /*donated_buffer_infos=*/nullptr);
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
CommonPjRtLoadedExecutable::ExecuteShardedImpl(
    absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
    const ExecuteOptions& options,
    std::optional<tsl::Future<void>>& returned_future, bool fill_future,
    std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos)
    const {
  if (options.multi_slice_config != nullptr) {
    ABSL_RETURN_IF_ERROR(load_state_->SetupMultiSliceConfig(
        GetExecutable(), options.multi_slice_config));
  }
  RunId run_id = options.launch_id != 0 ? RunId(options.launch_id)
                                        : RunId::CreateUniqueId();
  tsl::profiler::TraceMe traceme([&]() {
    return tsl::profiler::TraceMeEncode(
        absl::StrFormat("CommonPjRtLoadedExecutable::ExecuteSharded (%s)",
                        name()),
        {{"name", name()},
         {"num_replicas", num_replicas()},
         {"num_partitions", num_partitions()},
         {"num_addressable_devices", addressable_devices_.size()}});
  });
  for (int i = 0; i < addressable_devices_.size(); ++i) {
    if (addressable_devices_[i] == device) {
      ABSL_RETURN_IF_ERROR(ValidateHostTransferCallbacks(
          options.send_callbacks, options.recv_callbacks, /*num_devices=*/1));
      ABSL_ASSIGN_OR_RETURN(auto result,
                       ExecuteHelperOnSingleDevice(
                           argument_handles, run_id,
                           addressable_device_logical_ids_[i].replica,
                           addressable_device_logical_ids_[i].partition,
                           options, fill_future, device, donated_buffer_infos));
      returned_future = std::move(result.future);
      return std::move(result.buffers);
    }
  }
  return InvalidArgument(
      "ExecuteShard attempted to execute on device id %d which is not "
      "addressable by this client",
      device->global_device_id().value());
}

PjRtLoadedExecutable::ResultWithDonationRecovery
CommonPjRtLoadedExecutable::MakeResultWithDonationRecovery(
    std::vector<std::unique_ptr<PjRtBuffer>> output_buffers,
    std::vector<CommonPjRtBuffer::DonatedBufferInfo> donated_buffer_infos,
    const tsl::Future<void>& execution_future) const {
  ResultWithDonationRecovery res;
  res.output_buffers = std::move(output_buffers);

  CommonPjRtClient* client_ptr = client();
  auto mint_recovered_buffers = [client_ptr,
                                 donated_buffer_infos =
                                     std::move(donated_buffer_infos)]() mutable
      -> std::vector<std::unique_ptr<PjRtBuffer>> {
    std::vector<std::unique_ptr<PjRtBuffer>> recovered(
        donated_buffer_infos.size());
    for (size_t i = 0; i < donated_buffer_infos.size(); ++i) {
      auto& info = donated_buffer_infos[i];
      if (!info.raw_buffer) {
        recovered[i] = nullptr;
        continue;
      }

      auto ready_event_or = client_ptr->CreateDeviceEvent(
          info.memory_space, tsl::Future<void>(absl::OkStatus()));
      PjRtDeviceEventRef ready_event;
      if (ready_event_or.ok()) {
        ready_event = std::move(*ready_event_or);
      } else {
        ready_event =
            PjRtDeviceEventRef(tsl::MakeConstructedAsyncValueRef<bool>(true));
      }

      absl::InlinedVector<PjRtDeviceEventRef, 2> def_events;
      def_events.push_back(std::move(ready_event));

      auto tracked_buf = std::make_unique<AbstractTrackedDeviceBuffer>(
          std::move(info.raw_buffer), std::move(def_events),
          client_ptr->use_stream_based_compaction());
      recovered[i] = std::make_unique<CommonPjRtBufferImpl>(
          info.shape, std::move(tracked_buf), info.memory_space);
    }
    return recovered;
  };

  auto [recovery_promise, recovery_future] =
      tsl::MakePromise<std::vector<std::unique_ptr<PjRtBuffer>>>();
  execution_future.OnReady(
      [client_ptr, recovery_promise = std::move(recovery_promise),
       mint_recovered_buffers =
           std::move(mint_recovered_buffers)](absl::Status status) mutable {
        if (status.ok()) {
          recovery_promise.Set(std::vector<std::unique_ptr<PjRtBuffer>>{});
        } else if (client_ptr->raw_client()->CanRecoverDonation(status)) {
          recovery_promise.Set(mint_recovered_buffers());
        } else {
          recovery_promise.Set(status);
        }
      });

  res.recovery_future = std::move(recovery_future);
  return res;
}

absl::StatusOr<PjRtLoadedExecutable::ResultWithDonationRecovery>
CommonPjRtLoadedExecutable::ExecuteShardedWithDonationRecovery(
    absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
    const ExecuteOptions& options,
    std::optional<tsl::Future<void>>& returned_future) const {
  std::vector<CommonPjRtBuffer::DonatedBufferInfo> donated_buffer_infos;

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<PjRtBuffer>> output_buffers,
      ExecuteShardedImpl(argument_handles, device, options, returned_future,
                         /*fill_future=*/true, &donated_buffer_infos));
  CHECK(returned_future.has_value());

  return MakeResultWithDonationRecovery(std::move(output_buffers),
                                        std::move(donated_buffer_infos),
                                        *returned_future);
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
CommonPjRtLoadedExecutable::ExecutePortable(
    absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
    const ExecuteOptions& options,
    std::optional<tsl::Future<void>>& returned_future, bool fill_future) const {
  return ExecutePortableImpl(argument_handles, device, options, returned_future,
                             fill_future, /*donated_buffer_infos=*/nullptr);
}

absl::StatusOr<std::vector<std::unique_ptr<PjRtBuffer>>>
CommonPjRtLoadedExecutable::ExecutePortableImpl(
    absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
    const ExecuteOptions& options,
    std::optional<tsl::Future<void>>& returned_future, bool fill_future,
    std::vector<CommonPjRtBuffer::DonatedBufferInfo>* donated_buffer_infos)
    const {
  tsl::profiler::TraceMe traceme([&]() {
    return tsl::profiler::TraceMeEncode(
        absl::StrFormat("CommonPjRtLoadedExecutable::ExecutePortable (%s)",
                        name()),
        {{"name", name()},
         {"num_replicas", num_replicas()},
         {"num_partitions", num_partitions()},
         {"num_addressable_devices", addressable_devices_.size()}});
  });
  if (num_replicas() != 1 || num_partitions() != 1) {
    return InvalidArgument(
        "ExecutePortable expects a single-core executable but gets "
        "one with %d replica %d partition",
        num_replicas(), num_partitions());
  }
  if (device == nullptr) {
    return InvalidArgument("ExecutePortable expects a device to be specified");
  }
  if (!device->IsAddressable()) {
    return InvalidArgument(
        "ExecutePortable attempted to execute on device id %d which is not "
        "addressable by this client",
        device->global_device_id().value());
  }
  if (device_assignment_ != nullptr) {
    return InvalidArgument(
        "device_assignment_ must not be set if device is provided.");
  }

  ABSL_RETURN_IF_ERROR(ValidateHostTransferCallbacks(
      options.send_callbacks, options.recv_callbacks, /*num_devices=*/1));
  VLOG(1) << "ExecutePortable executes single-core portable executable "
          << name();
  RunId run_id = options.launch_id != 0 ? RunId(options.launch_id)
                                        : RunId::CreateUniqueId();
  ABSL_ASSIGN_OR_RETURN(auto result, ExecuteHelperOnSingleDevice(
                                    argument_handles, run_id,
                                    /*replica=*/0,
                                    /*partition=*/0, options, fill_future,
                                    device, donated_buffer_infos));
  returned_future = std::move(result.future);
  return std::move(result.buffers);
}

absl::StatusOr<PjRtLoadedExecutable::ResultWithDonationRecovery>
CommonPjRtLoadedExecutable::ExecutePortableWithDonationRecovery(
    absl::Span<PjRtBuffer* const> argument_handles, PjRtDevice* device,
    const ExecuteOptions& options,
    std::optional<tsl::Future<void>>& returned_future) const {
  std::vector<CommonPjRtBuffer::DonatedBufferInfo> donated_buffer_infos;

  ABSL_ASSIGN_OR_RETURN(
      std::vector<std::unique_ptr<PjRtBuffer>> output_buffers,
      ExecutePortableImpl(argument_handles, device, options, returned_future,
                          /*fill_future=*/true, &donated_buffer_infos));
  CHECK(returned_future.has_value());

  return MakeResultWithDonationRecovery(std::move(output_buffers),
                                        std::move(donated_buffer_infos),
                                        *returned_future);
}

absl::StatusOr<std::vector<std::vector<std::unique_ptr<PjRtBuffer>>>>
CommonPjRtLoadedExecutable::Execute(
    absl::Span<const std::vector<PjRtBuffer*>> argument_handles,
    const ExecuteOptions& options,
    std::optional<std::vector<tsl::Future<void>>>& returned_futures) const {
  if (options.multi_slice_config != nullptr) {
    ABSL_RETURN_IF_ERROR(load_state_->SetupMultiSliceConfig(
        GetExecutable(), options.multi_slice_config));
  }
  if (addressable_devices_.size() == 1 && argument_handles.size() == 1 &&
      IsCpuId(client()->platform_id())) {
    std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> wrapped_results(1);
    RunId run_id = options.launch_id != 0 ? RunId(options.launch_id)
                                          : RunId::CreateUniqueId();
    // Fast-path if there is only one device — run the computation on the
    // current thread.
    const int replica = addressable_device_logical_ids_[0].replica;
    const int partition = addressable_device_logical_ids_[0].partition;

    if (auto unoptimized_hlo_module =
            GetExecutable()->GetUnoptimizedHloModule()) {
      ABSL_ASSIGN_OR_RETURN(auto hlo_module, GetExecutable()->GetHloModule());
      HloUnoptimizedSnapshot hlo_snapshot;
      *hlo_snapshot.mutable_hlo_module() = *std::move(unoptimized_hlo_module);
      for (const auto& argument_handle : argument_handles) {
        HloInputs hlo_inputs;
        for (const auto& buffer : argument_handle) {
          ABSL_ASSIGN_OR_RETURN(auto literal, buffer->ToLiteral().Await());
          *hlo_inputs.add_arguments() = literal->ToProto();
        }
        *hlo_snapshot.add_partitions() = std::move(hlo_inputs);
      }

      DumpHloUnoptimizedSnapshotIfEnabled(hlo_snapshot,
                                          hlo_module->config().debug_options());
    }
    ABSL_ASSIGN_OR_RETURN(auto result,
                     ExecuteHelperOnSingleDevice(argument_handles[0], run_id,
                                                 replica, partition, options,
                                                 returned_futures.has_value(),
                                                 addressable_devices_[0]));

    wrapped_results[0] = std::move(result.buffers);

    if (returned_futures.has_value()) {
      returned_futures->push_back(std::move(*result.future));
    }

    return wrapped_results;
  }

  if (input_hlo_snapshot_bits()) {
    HloUnoptimizedSnapshot hlo_snapshot;
    *hlo_snapshot.mutable_hlo_module() = input_hlo_snapshot_bits()->hlo_module;
    for (const auto& argument_handle : argument_handles) {
      HloInputs hlo_inputs;
      for (const auto& buffer : argument_handle) {
        ABSL_ASSIGN_OR_RETURN(auto literal, buffer->ToLiteral().Await());
        *hlo_inputs.add_arguments() = literal->ToProto();
      }
      *hlo_snapshot.add_partitions() = std::move(hlo_inputs);
    }
    DumpHloUnoptimizedSnapshotIfEnabled(
        hlo_snapshot, input_hlo_snapshot_bits()->debug_options);
  }
  RunId run_id = options.launch_id != 0 ? RunId(options.launch_id)
                                        : RunId::CreateUniqueId();
  int num_addressable_devices = addressable_devices_.size();

  VLOG(1) << absl::StreamFormat(
      "CommonPjRtLoadedExecutable::Execute: run_id=%d, execution_mode=%v",
      run_id.ToInt(), options.execution_mode);

  if (!client()->allows_execute_recursion() &&
      ThisThreadIsInsideHostCallback()) {
    // Because TPU is single threaded, and the host callback currently blocking
    // the TPU, we should not initiate any outstanding computations because that
    // risks deadlocking the TPU.
    return InvalidArgument("Execute() called from inside host callback.");
  }

  tsl::profiler::TraceMeProducer producer(
      [&] {
        return tsl::profiler::TraceMeEncode(
            absl::StrFormat("CommonPjRtLoadedExecutable::Execute (%s)", name()),
            {{"run_id", run_id.ToInt()},
             {"execution_mode", absl::StrCat(options.execution_mode)},
             {"name", name()},
             {"num_replicas", num_replicas()},
             {"num_partitions", num_partitions()},
             {"num_addressable_devices", num_addressable_devices}});
      },
      tsl::profiler::ContextType::kPjRt, run_id.ToInt());

  if (argument_handles.size() != num_addressable_devices) {
    return InvalidArgument(
        "Attempted to execute with %d argument lists when local device "
        "count is %d (total replica count: %d, partition count: %d)",
        argument_handles.size(), num_addressable_devices, num_replicas(),
        num_partitions());
  }

  VLOG(1) << "Executing computation " << name()
          << "; num_replicas=" << num_replicas()
          << " num_partitions=" << num_partitions()
          << " num_addressable_devices=" << num_addressable_devices;

  ABSL_RETURN_IF_ERROR(ValidateHostTransferCallbacks(options.send_callbacks,
                                                options.recv_callbacks,
                                                addressable_devices_.size()));

  std::vector<absl::StatusOr<Result>> results(num_addressable_devices);
  if (num_addressable_devices == 1) {
    // Fast-path if there is only one device — run the computation on the
    // current thread.
    const int replica = addressable_device_logical_ids_[0].replica;
    const int partition = addressable_device_logical_ids_[0].partition;
    results[0] = ExecuteHelperOnSingleDevice(
        argument_handles[0], run_id, replica, partition, options,
        returned_futures.has_value(), addressable_devices_[0]);
  } else {
    absl::Mutex mu;
    int preparing = num_addressable_devices;
    int launching = num_addressable_devices;
    int failed = 0;
    absl::Status first_failure_status;
    const bool profiling_requested = options.execution_profile != nullptr;
    // A synchronous execution finishes before Execute returns, so that nothing
    // can be queued behind it while its host callbacks run. PjRt-IFRT runs
    // every program with host callbacks this way, but only the CPU runtime
    // honors it. A dispatch from inside a host callback does not wait: it may
    // be queued behind the program running the callback, because collectives
    // launch one at a time. Threads that a callback starts, such as
    // thread_map's, are outside its scope, so a dispatch from one of them
    // waits here, and deadlocks if the callback joins that thread.
    const bool sync_wait =
        options.execution_mode == ExecuteOptions::ExecutionMode::kSynchronous &&
        IsCpuId(client()->platform_id()) && !ThisThreadIsInsideHostCallback();
    std::vector<ExecutionProfile> device_execution_profiles;
    if (profiling_requested) {
      device_execution_profiles.resize(num_addressable_devices,
                                       *options.execution_profile);
    }

    {
      // The gang_schedule mutex ensures that all calls to Schedule() happen
      // atomically and cannot interleave with calls to Execute on other
      // threads. If calls to Schedule are not atomic, then the threads can get
      // stuck waiting for done_preparing to become true.
      absl::MutexLock gang_schedule(client()->gang_scheduler());
      auto context_id = producer.GetContextId();
      for (int i = 0; i < num_addressable_devices; ++i) {
        const int replica = addressable_device_logical_ids_[i].replica;
        const int partition = addressable_device_logical_ids_[i].partition;
        PjRtDevice* device = addressable_devices_[i];
        client()->LaunchOnDevice(device, [&, context_id, i, replica, partition,
                                          device] {
          tsl::profiler::TraceMeConsumer consumer(
              [&] {
                return tsl::profiler::TraceMeEncode(
                    absl::StrFormat(
                        "[%d] CommonPjRtLoadedExecutable::Execute (%s)", i,
                        name()),
                    {{"name", name()},
                     {"replica", replica},
                     {"partition", partition},
                     {"global_device_id", device->global_device_id()}});
              },
              tsl::profiler::ContextType::kPjRt, context_id);

          // Two phase launch. Phase 1: Prepare on all cores. Abort
          // launch on prepare failure.
          ExecuteOptions device_options = options;
          if (profiling_requested) {
            device_options.execution_profile = &device_execution_profiles[i];
          }
          std::optional<ExecuteLaunchArgs> launch_args;
          absl::Status launch_status = ExecutePrepareWithOomRetries(
              launch_args, argument_handles[i], run_id, replica, partition,
              device_options, /*host_callback_idx=*/i, device);
          // Wait for prepare to finish on all cores.
          if (client()->supports_two_phase_launch()) {
            absl::MutexLock lock(mu);
            if (!launch_status.ok()) {
              if (failed == 0) {
                first_failure_status = launch_status;
              }
              failed++;
            }
            preparing--;
            auto done_preparing = [&]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
              return preparing == 0;
            };
            mu.Await(absl::Condition(&done_preparing));
            if (failed > 0) {
              // Poison results for all cores.
              results[i] = first_failure_status;
              // Abort phase 2 if Prepare fails for any core.
              --launching;
              return;
            }
          } else {
            // Non-two-phase clients have no barrier to participate in, but
            // the Prepare status must still be checked before Launch:
            // launch_args.executable is only populated on Prepare success.
            if (!launch_status.ok()) {
              results[i] = launch_status;
              absl::MutexLock lock(mu);
              --launching;
              return;
            }
          }

          // Phase 2: Launch. It cannot fail.
          results[i] =
              ExecuteLaunch(*launch_args, returned_futures.has_value() ||
                                              profiling_requested || sync_wait);

          absl::MutexLock lock(mu);
          --launching;
        });
      }
    }

    // Wait until we either fail Phase 1 or completes two phases.
    tsl::profiler::TraceMe trace_wait("Wait for LaunchOnDevice completion");
    auto done = [&]() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu) {
      return launching == 0;
    };
    absl::MutexLock lock(mu);
    mu.Await(absl::Condition(&done));

    if (profiling_requested) {
      absl::Status execution_status = absl::OkStatus();
      for (auto& result : results) {
        if (result.ok()) {
          CHECK(result->future.has_value());
          absl::Status status = result->future->Await();
          if (execution_status.ok() && !status.ok()) {
            execution_status = std::move(status);
          }
        }
      }
      if (!execution_status.ok()) {
        return execution_status;
      }
      // Return the profile from device 0 because current API supports only a
      // single profile.
      *options.execution_profile = std::move(device_execution_profiles.front());
    }
    if (sync_wait) {
      for (const auto& result : results) {
        // Errors still reach the caller through the outputs.
        if (result.ok() && result->future.has_value()) {
          tsl::BlockUntilReady(result->future->async_value());
        }
      }
    }
  }
  VLOG(3) << "Replicated execution complete.";

  std::vector<std::vector<std::unique_ptr<PjRtBuffer>>> wrapped_results(
      num_addressable_devices);
  if (returned_futures.has_value()) {
    returned_futures->reserve(num_addressable_devices);
  }
  for (int i = 0; i < num_addressable_devices; ++i) {
    const int replica = addressable_device_logical_ids_[i].replica;
    const int partition = addressable_device_logical_ids_[i].partition;
    auto& statusor = results[i];
    if (!statusor.ok()) {
      if (absl::IsResourceExhausted(statusor.status())) {
        client()->CallOomHandlers();
      }
      if (returned_futures.has_value()) {
        returned_futures->clear();
      }
      if (num_addressable_devices == 1) {
        return statusor.status();
      }
      return AppendStatus(
          statusor.status(),
          absl::StrFormat("while running replica %d and partition %d of a "
                          "replicated computation (other "
                          "replicas may have failed as well).",
                          replica, partition));
    }
    wrapped_results[i] = std::move(statusor->buffers);
    if (returned_futures.has_value()) {
      returned_futures->push_back(*std::move(statusor->future));
    }
  }
  return wrapped_results;
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::CopyToCpuMemorySpace(xla::Shape dst_shape,
                                           PjRtMemorySpace* dst_memory_space) {
  auto* dst_client =
      dynamic_cast<CommonPjRtClient*>(dst_memory_space->client());
  if (!dst_client) {
    return absl::InvalidArgumentError(
        "CopyToCpuMemorySpace only supported across CommonPjRtClient "
        "subclassed clients");
  }
  auto shared_dst_shape =
      std::make_shared<const xla::Shape>(std::move(dst_shape));
  ABSL_ASSIGN_OR_RETURN(
      int64_t on_device_bytes_count,
      dst_client->GetOnDeviceBytesCount(dst_memory_space, *shared_dst_shape));
  ABSL_ASSIGN_OR_RETURN(
      auto dst_raw_buffer,
      dst_client->AllocateRawBuffer(dst_memory_space, on_device_bytes_count,
                                    /*retry_on_oom=*/true, {}));
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventRef definition_event;
  ABSL_ASSIGN_OR_RETURN(std::tie(definition_event_promise, definition_event),
                   dst_client->CreateLinkedEventPromise(dst_memory_space, ""));
  ABSL_ASSIGN_OR_RETURN(
      auto buffer,
      dst_client->DefineBuffer(shared_dst_shape, dst_memory_space,
                               dst_raw_buffer, {std::move(definition_event)}));
  auto* base_ptr = dst_raw_buffer->GetHostPointer();
  std::unique_ptr<MutableLiteralBase> literal;
  bool needs_second_copy = false;
  if (!primitive_util::IsSubByteNonPredType(shared_dst_shape->element_type()) &&
      base_ptr) {
    literal = std::make_unique<MutableBorrowingLiteral>(
        reinterpret_cast<char*>(base_ptr), *shared_dst_shape);
  } else {
    literal = std::make_unique<Literal>(*shared_dst_shape);
    needs_second_copy = true;
  }

  auto copied = ToLiteral(literal.get());
  copied.OnReady([literal = std::move(literal), dst_client, needs_second_copy,
                  dst_raw_buffer = std::move(dst_raw_buffer),
                  shared_dst_shape = std::move(shared_dst_shape),
                  definition_event_promise = std::move(
                      definition_event_promise)](absl::Status status) mutable {
    if (!status.ok()) {
      definition_event_promise.SetError(status);
    } else {
      absl::StatusOr<PjRtDeviceEventRef> status_or_h2d_transfer_event;
      if (needs_second_copy) {
        status_or_h2d_transfer_event = dst_client->LinearizeInto(
            *literal, *shared_dst_shape,
            PjRtClient::HostBufferSemantics::kImmutableUntilTransferCompletes,
            dst_raw_buffer);
        if (!status_or_h2d_transfer_event.ok()) {
          definition_event_promise.SetError(
              status_or_h2d_transfer_event.status());
        } else {
          status_or_h2d_transfer_event.value().AndThen(
              [literal = std::move(literal)] {});
          definition_event_promise.Set(
              *std::move(status_or_h2d_transfer_event));
        }
      } else {
        definition_event_promise.SetReady();
      }
    }
  });

  return buffer;
}

static absl::AnyInvocable<void(absl::Status) &&> ToAllocationCallback(
    ::tsl::AsyncValueRef<bool> allocation_event) {
  if (!allocation_event) {
    return {};
  }
  return [allocation_event =
              std::move(allocation_event)](absl::Status status) mutable {
    if (status.ok()) {
      allocation_event.SetStateConcrete();
    } else {
      allocation_event.SetError(status);
    }
  };
}

static std::optional<std::string> GetCurrentCopyDebugInfo(
    const CommonPjRtClient& client) {
  if (!client.event_tracking_enabled()) {
    return std::nullopt;
  }
  const tsl::profiler::MemoryDebugAnnotation& current_anno =
      tsl::profiler::ScopedMemoryDebugAnnotation::CurrentAnnotation();
  if (!current_anno.pending_op_name.empty() &&
      !current_anno.pending_region_type.empty()) {
    return absl::StrCat(current_anno.pending_op_name, " ",
                        current_anno.pending_region_type);
  }
  return std::nullopt;
}

// Formats the initial tracked event description for a copy handle, attaching
// `debug_info` when present.
static std::string FormatCopyHandleEvent(
    const CommonPjRtClient& client, absl::string_view handle_name,
    const std::optional<std::string>& debug_info) {
  if (!client.event_tracking_enabled()) {
    return "";
  }
  if (debug_info.has_value()) {
    return absl::StrCat(handle_name, " Op:", *debug_info);
  }
  return std::string(handle_name);
}

static uint64_t NextCopyTransferId() {
  static std::atomic<uint64_t> start_transfer_id = []() {
    absl::BitGen bits;
    return absl::Uniform<uint64_t>(bits);
  }();
  return start_transfer_id.fetch_add(1, std::memory_order_relaxed);
}

static void RecordCopyTransferEvents(
    CommonPjRtClient& client, PjRtMemorySpace* src_memory_space,
    const PjRtDeviceEventPromiseRef& src_usage_event_promise,
    PjRtMemorySpace* dst_memory_space,
    const PjRtDeviceEventPromiseRef& dst_definition_event_promise) {
  if (!client.event_tracking_enabled()) {
    return;
  }
  const uint64_t transfer_id = NextCopyTransferId();
  const std::string op_suffix =
      absl::StrCat(" Op:", GetCurrentCopyDebugInfo(client).value_or(""));
  client.SetEventDescription(
      dst_memory_space, dst_definition_event_promise.event(),
      absl::StrCat("CopyToMemorySpace CrossDeviceSink: ", transfer_id,
                   op_suffix));
  client.SetEventDescription(src_memory_space, src_usage_event_promise.event(),
                             absl::StrCat("CopyToMemorySpace CrossDeviceSrc: ",
                                          transfer_id, op_suffix));
}

// Allocates `dst_raw_buffer` if null, or validates its byte size when reusing a
// donated destination buffer. Creates `definition_event_promise` and wraps
// `dst_raw_buffer` in `dst_buffer`.
static absl::Status AllocateCopyDestinationBuffer(
    CommonPjRtClient* dst_client, PjRtMemorySpace* dst_memory_space,
    const std::shared_ptr<const xla::Shape>& dst_shape,
    absl::string_view event_desc,
    const ::tsl::AsyncValueRef<bool>& allocation_event,
    PjRtDeviceEventPromiseRef& definition_event_promise,
    PjRtRawBufferRef& dst_raw_buffer, std::unique_ptr<PjRtBuffer>& dst_buffer) {
  absl::Status status = [&]() -> absl::Status {
    ABSL_ASSIGN_OR_RETURN(
        const int64_t on_device_bytes_count,
        dst_client->GetOnDeviceBytesCount(dst_memory_space, *dst_shape));
    PjRtDeviceEventRef definition_event;
    ABSL_ASSIGN_OR_RETURN(
        std::tie(definition_event_promise, definition_event),
        dst_client->CreateLinkedEventPromise(dst_memory_space, event_desc));
    if (dst_raw_buffer) {
      if (dst_raw_buffer->GetOnDeviceSizeInBytes() != on_device_bytes_count) {
        return InvalidArgument(
            "Invalid buffer passed to CommonCopyToMemorySpace: %d vs %d",
            dst_raw_buffer->GetOnDeviceSizeInBytes(), on_device_bytes_count);
      }
    } else {
      ABSL_ASSIGN_OR_RETURN(
          dst_raw_buffer,
          dst_client->AllocateRawBuffer(dst_memory_space, on_device_bytes_count,
                                        /*retry_on_oom=*/true,
                                        PjRtDeviceEventRef(allocation_event)));
    }
    ABSL_ASSIGN_OR_RETURN(
        dst_buffer,
        dst_client->DefineBuffer(dst_shape, dst_memory_space, dst_raw_buffer,
                                 {std::move(definition_event)}));
    return absl::OkStatus();
  }();
  if (!status.ok()) {
    if (allocation_event) {
      allocation_event.SetError(status);
    }
    if (definition_event_promise) {
      definition_event_promise.SetError(status);
    }
  }
  return status;
}

// Acquires a scoped raw-buffer read hold on `src_buffer`, appending its
// definition events to `definition_events` and creating a linked usage event.
static absl::Status AcquireCopySourceBuffer(
    CommonPjRtBuffer* src_buffer, CommonPjRtClient* event_client,
    absl::string_view event_desc, PjRtRawBufferRef& src_raw_buffer,
    PjRtDeviceEventRefVector& definition_events,
    PjRtDeviceEventPromiseRef& src_usage_event_promise) {
  PjRtMemorySpace* const src_memory_space = src_buffer->memory_space();
  return src_buffer->AcquireScopedRawBuffer(
      [&](PjRtRawBufferRef buf_raw_buffer,
          PjRtDeviceEventRefVector buf_definition_events)
          -> absl::StatusOr<PjRtDeviceEventRef> {
        src_raw_buffer = std::move(buf_raw_buffer);
        if (definition_events.empty()) {
          definition_events = std::move(buf_definition_events);
        } else {
          ConsumeEvents(std::move(buf_definition_events),
                        [&](PjRtDeviceEventRef&& ev) {
                          definition_events.push_back(std::move(ev));
                        });
        }
        PjRtDeviceEventRef usage_event;
        ABSL_ASSIGN_OR_RETURN(std::tie(src_usage_event_promise, usage_event),
                         event_client->CreateLinkedEventPromise(
                             src_memory_space, event_desc));
        return usage_event;
      });
}

// Forwards a dependency error when either the source or a donated destination
// has no backing raw buffer.
static void PropagateNullRawBufferError(
    CommonPjRtClient* client, PjRtRawBufferRef dst_raw_buffer,
    PjRtDeviceEventRefVector dependency_events,
    PjRtDeviceEventSpan control_deps,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    ::tsl::AsyncValueRef<bool> allocation_event) {
  PjRtDeviceEventSpan deps_span(dependency_events);
  ScopedLauncher launcher(
      [dst_raw_buffer = std::move(dst_raw_buffer),
       dependency_events = std::move(dependency_events),
       definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       allocation_event = std::move(allocation_event)]() mutable {
        auto set_error = [&](absl::Status status) {
          if (allocation_event) {
            allocation_event.SetError(status);
          }
          definition_event_promise.SetError(status);
          // No read of the source buffer is scheduled, and any source error is
          // already in its definition events, so leave its usage events clean
          // for later donations.
          src_usage_event_promise.SetReady();
        };
        absl::Status status = xla::GetErrors(dependency_events);
        if (!status.ok()) {
          set_error(status);
          return;
        }
        set_error(absl::InternalError(
            "raw_buffer is nullptr for copy but no dependency events were "
            "errors."));
      },
      client->async_work_runner());
  launcher.AddDependency(deps_span);
  launcher.AddDependency(control_deps);
}

static absl::Status CommonCopyToMemorySpace(
    CommonPjRtBuffer* src_buffer, PjRtMemorySpace* dst_memory_space,
    std::shared_ptr<const xla::Shape> dst_shape, absl::string_view event_name,
    PjRtDeviceEventPromiseRef& definition_event_promise,
    PjRtDeviceEventPromiseRef& src_usage_event_promise,
    PjRtRawBufferRef& src_raw_buffer, PjRtRawBufferRef& dst_raw_buffer,
    std::unique_ptr<PjRtBuffer>& dst_buffer,
    PjRtDeviceEventRefVector& definition_events,
    ::tsl::AsyncValueRef<bool>& allocation_event) {
  CommonPjRtClient* const src_client =
      absl::down_cast<CommonPjRtClient*>(src_buffer->client());
  CommonPjRtClient* const dst_client =
      dynamic_cast<CommonPjRtClient*>(dst_memory_space->client());
  if (!dst_client) {
    return absl::InvalidArgumentError(
        "CommonCopyToMemorySpace only supported across CommonPjRtClient "
        "subclassed clients");
  }

  const std::optional<std::string> debug_info =
      GetCurrentCopyDebugInfo(*dst_client);
  const uint64_t transfer_id = NextCopyTransferId();
  allocation_event = dst_client->CreateAllocationEventForTransfers(
      dst_memory_space, debug_info);
  ABSL_RETURN_IF_ERROR(AllocateCopyDestinationBuffer(
      dst_client, dst_memory_space, dst_shape,
      dst_client->event_tracking_enabled()
          ? absl::StrCat(event_name, " CrossDeviceSink: ", transfer_id,
                         " Op:", debug_info.value_or(""))
          : std::string(),
      allocation_event, definition_event_promise, dst_raw_buffer, dst_buffer));

  absl::Status status = AcquireCopySourceBuffer(
      src_buffer, dst_client,
      src_client->event_tracking_enabled()
          ? absl::StrCat(event_name, " CrossDeviceSrc: ", transfer_id,
                         " Op:", debug_info.value_or(""))
          : std::string(),
      src_raw_buffer, definition_events, src_usage_event_promise);
  if (!status.ok()) {
    if (allocation_event) {
      allocation_event.SetError(status);
    }
    definition_event_promise.SetError(status);
    return status;
  }

  if (!src_raw_buffer) {
    PropagateNullRawBufferError(
        src_client, std::move(dst_raw_buffer), std::move(definition_events),
        /*control_deps=*/{}, std::move(definition_event_promise),
        std::move(src_usage_event_promise), std::move(allocation_event));
  }

  return absl::OkStatus();
}

namespace {

struct DonatedCopyDestination {
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtRawBufferRef raw_buffer;
  std::unique_ptr<PjRtBuffer> buffer;
  PjRtDeviceEventRefVector definition_events;
  PjRtDeviceEventRefVector control_deps;
};

// Donates `donated_dst`, validating mutability and defining a replacement
// buffer of `dst_shape` without allocating when `donated_dst` has no backing
// raw buffer. On error, `donated_dst` is not consumed.
absl::StatusOr<DonatedCopyDestination> AcquireDonatedCopyDestination(
    CommonPjRtClient* dst_client, CommonPjRtBuffer* donated_dst,
    const std::shared_ptr<const xla::Shape>& dst_shape,
    absl::string_view event_desc) {
  PjRtMemorySpace* const dst_memory_space = donated_dst->memory_space();
  CommonPjRtBuffer::ScopedHold hold =
      donated_dst->GetBufferWithHold(CommonPjRtBuffer::ScopedHold::kDonation);
  if (!hold.ok()) {
    return InvalidArgument("Invalid donated destination buffer: %s",
                           hold.status().ToString());
  }
  PjRtRawBufferRef dst_raw_buffer = hold.buffer()->raw_buffer();
  if (dst_raw_buffer != nullptr && !dst_raw_buffer->is_mutable()) {
    return InvalidArgument("Cannot donate immutable destination buffer");
  }
  PjRtDeviceEventPromiseRef definition_event_promise;
  std::unique_ptr<PjRtBuffer> dst_buffer;
  if (dst_raw_buffer != nullptr) {
    ABSL_RETURN_IF_ERROR(AllocateCopyDestinationBuffer(
        dst_client, dst_memory_space, dst_shape, event_desc,
        /*allocation_event=*/{}, definition_event_promise, dst_raw_buffer,
        dst_buffer));
  } else {
    PjRtDeviceEventRef definition_event;
    ABSL_ASSIGN_OR_RETURN(
        std::tie(definition_event_promise, definition_event),
        dst_client->CreateLinkedEventPromise(dst_memory_space, event_desc));
    absl::StatusOr<std::unique_ptr<PjRtBuffer>> defined_buffer =
        dst_client->DefineBuffer(dst_shape, dst_memory_space,
                                 /*raw_buffer=*/{},
                                 {std::move(definition_event)});
    if (!defined_buffer.ok()) {
      definition_event_promise.SetError(defined_buffer.status());
      return defined_buffer.status();
    }
    dst_buffer = *std::move(defined_buffer);
  }
  PjRtDeviceEventRefVector definition_events =
      hold.buffer()->GetDefinitionDeviceEvents();
  PjRtDeviceEventRefVector control_deps =
      hold.buffer()->GetPendingUsageDeviceEvents();
  hold.ConfirmDonation();
  return DonatedCopyDestination{
      .definition_event_promise = std::move(definition_event_promise),
      .raw_buffer = std::move(dst_raw_buffer),
      .buffer = std::move(dst_buffer),
      .definition_events = std::move(definition_events),
      .control_deps = std::move(control_deps),
  };
}

struct DonatedCopyTransfer {
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventPromiseRef src_usage_event_promise;
  PjRtRawBufferRef src_raw_buffer;
  PjRtRawBufferRef dst_raw_buffer;
  std::unique_ptr<PjRtBuffer> dst_buffer;
  PjRtDeviceEventRefVector definition_events;
  PjRtDeviceEventRefVector control_deps;
};

// Acquires `src_buffer` for reading and `donated_dst` for donation in
// source-before-destination hold order, validating mutability and defining
// `dst_buffer` without allocating when `donated_dst` has no backing raw buffer.
// When either buffer lacks a backing raw buffer, schedules error propagation
// and leaves `src_raw_buffer` and `dst_raw_buffer` null. Requires
// `src_buffer != donated_dst` so the source usage event is not captured in
// `control_deps`.
absl::StatusOr<DonatedCopyTransfer> AcquireDonatedCopy(
    CommonPjRtBuffer* src_buffer, CommonPjRtBuffer* donated_dst,
    const std::shared_ptr<const xla::Shape>& dst_shape,
    absl::string_view event_name) {
  CHECK_NE(src_buffer, donated_dst);
  CommonPjRtClient* const src_client =
      absl::down_cast<CommonPjRtClient*>(src_buffer->client());
  CommonPjRtClient* const dst_client =
      absl::down_cast<CommonPjRtClient*>(donated_dst->memory_space()->client());
  PjRtRawBufferRef src_raw_buffer;
  PjRtDeviceEventRefVector definition_events;
  PjRtDeviceEventPromiseRef src_usage_event_promise;
  const std::optional<std::string> debug_info =
      GetCurrentCopyDebugInfo(*dst_client);
  const uint64_t transfer_id = NextCopyTransferId();
  // Acquire the source first so its kUsage hold is converted and released
  // before taking the destination donation hold, avoiding an AB-BA hold
  // deadlock with concurrent operations that donate `src_buffer` while reading
  // `donated_dst`.
  ABSL_RETURN_IF_ERROR(AcquireCopySourceBuffer(
      src_buffer, dst_client,
      src_client->event_tracking_enabled()
          ? absl::StrCat(event_name, " CrossDeviceSrc: ", transfer_id,
                         " Op:", debug_info.value_or(""))
          : std::string(),
      src_raw_buffer, definition_events, src_usage_event_promise));
  absl::Cleanup release_src_usage = [&] {
    // Mark the unconsumed usage event ready so subsequent donations of the
    // source buffer do not hang or inherit a destination error.
    src_raw_buffer.reset();
    src_usage_event_promise.SetReady();
  };

  const std::string sink_event_desc =
      dst_client->event_tracking_enabled()
          ? absl::StrCat(event_name, " CrossDeviceSink: ", transfer_id,
                         " Op:", debug_info.value_or(""))
          : std::string();
  ABSL_ASSIGN_OR_RETURN(DonatedCopyDestination dst,
                   AcquireDonatedCopyDestination(dst_client, donated_dst,
                                                 dst_shape, sink_event_desc));
  auto& [definition_event_promise, dst_raw_buffer, dst_buffer, dst_events,
         control_deps] = dst;
  if (definition_events.empty()) {
    definition_events = std::move(dst_events);
  } else {
    ConsumeEvents(std::move(dst_events), [&](PjRtDeviceEventRef&& ev) {
      definition_events.push_back(std::move(ev));
    });
  }
  std::move(release_src_usage).Cancel();
  if (!src_raw_buffer || !dst_raw_buffer) {
    PropagateNullRawBufferError(
        src_client, std::move(dst_raw_buffer), std::move(definition_events),
        control_deps, std::move(definition_event_promise),
        std::move(src_usage_event_promise), /*allocation_event=*/{});
    return DonatedCopyTransfer{.dst_buffer = std::move(dst_buffer)};
  }
  return DonatedCopyTransfer{
      .definition_event_promise = std::move(definition_event_promise),
      .src_usage_event_promise = std::move(src_usage_event_promise),
      .src_raw_buffer = std::move(src_raw_buffer),
      .dst_raw_buffer = std::move(dst_raw_buffer),
      .dst_buffer = std::move(dst_buffer),
      .definition_events = std::move(definition_events),
      .control_deps = std::move(control_deps),
  };
}

}  // namespace

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::CopyFromCpuToMemorySpace(
    xla::Shape dst_shape, PjRtMemorySpace* dst_memory_space,
    PjRtBuffer* donated_dst) {
  tsl::profiler::TraceMe traceme("CopyToMemorySpace_FromCpu");
  CommonPjRtClient* const src_client =
      absl::down_cast<CommonPjRtClient*>(client());
  auto* dst_client =
      dynamic_cast<CommonPjRtClient*>(dst_memory_space->client());
  if (!dst_client) {
    return absl::InvalidArgumentError(
        "DirectCopyToMemorySpace only supported across CommonPjRtClient "
        "subclassed clients");
  }
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventPromiseRef src_usage_event_promise;
  PjRtRawBufferRef src_raw_buffer;
  PjRtRawBufferRef dst_raw_buffer;
  std::unique_ptr<PjRtBuffer> dst_buffer;
  PjRtDeviceEventRefVector definition_events;
  PjRtDeviceEventRefVector control_deps;
  ::tsl::AsyncValueRef<bool> allocation_event;
  auto shared_dst_shape =
      std::make_shared<const xla::Shape>(std::move(dst_shape));
  if (donated_dst == nullptr) {
    ABSL_RETURN_IF_ERROR(CommonCopyToMemorySpace(
        this, dst_memory_space, shared_dst_shape, "CopyToMemorySpace",
        definition_event_promise, src_usage_event_promise, src_raw_buffer,
        dst_raw_buffer, dst_buffer, definition_events, allocation_event));
  } else {
    if (donated_dst == this) {
      return absl::InvalidArgumentError(
          "CopyFromCpuToMemorySpace donated destination cannot be the same "
          "buffer as source.");
    }
    auto* common_donated_dst = dynamic_cast<CommonPjRtBuffer*>(donated_dst);
    if (!common_donated_dst) {
      return absl::InvalidArgumentError(
          "CopyFromCpuToMemorySpace requires a donated buffer backed by "
          "CommonPjRtBuffer");
    }
    if (common_donated_dst->memory_space() != dst_memory_space) {
      return InvalidArgument(
          "CopyFromCpuToMemorySpace donated destination memory space (%s) "
          "does not match target memory space (%s)",
          common_donated_dst->memory_space()->DebugString(),
          dst_memory_space->DebugString());
    }
    ABSL_ASSIGN_OR_RETURN(DonatedCopyTransfer transfer,
                     AcquireDonatedCopy(this, common_donated_dst,
                                        shared_dst_shape, "CopyToMemorySpace"));
    if (!transfer.src_raw_buffer || !transfer.dst_raw_buffer) {
      return std::move(transfer.dst_buffer);
    }
    definition_event_promise = std::move(transfer.definition_event_promise);
    src_usage_event_promise = std::move(transfer.src_usage_event_promise);
    src_raw_buffer = std::move(transfer.src_raw_buffer);
    dst_raw_buffer = std::move(transfer.dst_raw_buffer);
    dst_buffer = std::move(transfer.dst_buffer);
    definition_events = std::move(transfer.definition_events);
    control_deps = std::move(transfer.control_deps);
  }
  if (src_raw_buffer && dst_raw_buffer) {
    PjRtDeviceEventSpan deps_span(definition_events);
    ScopedLauncher launcher(
        [dst_raw_buffer = std::move(dst_raw_buffer),
         src_raw_buffer = std::move(src_raw_buffer), dst_client = dst_client,
         src_shape = on_device_shape(),
         device_shape = std::move(shared_dst_shape),
         definition_events = std::move(definition_events),
         definition_event_promise = std::move(definition_event_promise),
         src_usage_event_promise = std::move(src_usage_event_promise),
         allocation_event = std::move(allocation_event)]() mutable {
          auto set_error = [&](absl::Status status) {
            if (allocation_event) {
              allocation_event.SetError(status);
            }
            definition_event_promise.SetError(status);
            src_usage_event_promise.SetError(status);
          };
          absl::Status status = xla::GetErrors(definition_events);
          if (!status.ok()) {
            set_error(status);
            return;
          }
          auto* base_ptr = src_raw_buffer->GetHostPointer();
          if (!base_ptr) {
            set_error(absl::InternalError(
                "CopyFromCpuToMemorySpace expects that "
                "src_raw_buffer->GetHostPointer() is nonnull"));
            return;
          }
          if (allocation_event) {
            allocation_event.SetStateConcrete();
            allocation_event.reset();
          }
          std::unique_ptr<MutableLiteralBase> literal =
              std::make_unique<MutableBorrowingLiteral>(
                  reinterpret_cast<char*>(base_ptr), src_shape);
          auto* dst_memory_space = dst_raw_buffer->memory_space();
          absl::StatusOr<PjRtDeviceEventRef> h2d_transfer_event =
              dst_client->LinearizeInto(*literal, *device_shape,
                                        PjRtClient::HostBufferSemantics::
                                            kImmutableUntilTransferCompletes,
                                        std::move(dst_raw_buffer));
          if (!h2d_transfer_event.ok()) {
            set_error(h2d_transfer_event.status());
            return;
          }
          h2d_transfer_event->AndThen(
              [src_raw_buffer = std::move(src_raw_buffer),
               literal = std::move(literal),
               src_usage_event_promise = std::move(src_usage_event_promise)]() {
                src_usage_event_promise.SetReady();
              });
          if (dst_client->event_tracking_enabled()) {
            dst_client->AppendDescriptionToEvent(
                dst_memory_space, h2d_transfer_event->ptr(),
                " TransferToDevice ", {definition_event_promise.event()});
          }
          definition_event_promise.Set(*std::move(h2d_transfer_event));
        },
        src_client->async_work_runner());
    launcher.AddDependency(deps_span);
    launcher.AddDependency(control_deps);
  }
  return dst_buffer;
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::CopyToMemorySpace(PjRtMemorySpace* dst_memory_space) {
  // Copying across PjRtClients involves a copy through the host.
  if (dst_memory_space->client() == client()) {
    ABSL_ASSIGN_OR_RETURN(auto dest_shape,
                     client()->GetCopyDestinationShape(
                         on_device_shape(), memory_space(), dst_memory_space));
    if (xla::Shape::Equal().IgnoreMemorySpaceInLayout()(dest_shape,
                                                        on_device_shape())) {
      return DirectCopyToMemorySpace(dst_memory_space);
    }
    if (!primitive_util::IsSubByteNonPredType(dest_shape.element_type())) {
      if (client()->IsOnCpu(dst_memory_space) &&
          xla::LayoutUtil::IsMonotonicWithDim0Major(dest_shape.layout()) &&
          dest_shape.layout().tiles().empty()) {
        return CopyToCpuMemorySpace(std::move(dest_shape), dst_memory_space);
      }
      if (client()->IsOnCpu(memory_space()) &&
          xla::LayoutUtil::IsMonotonicWithDim0Major(
              on_device_shape().layout()) &&
          on_device_shape().layout().tiles().empty()) {
        return CopyFromCpuToMemorySpace(std::move(dest_shape),
                                        dst_memory_space);
      }
    }
  }
  if (auto* other_client =
          dynamic_cast<CommonPjRtClient*>(dst_memory_space->client())) {
    return CopyToMemorySpaceFallbackThroughLiteral(dst_memory_space);
  } else {
    return CopyToMemorySpaceSyncThroughLiteral(dst_memory_space);
  }
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::CopyToMemorySpace(
    PjRtMemorySpace* dst_memory_space,
    std::optional<PjRtRawBufferRef> donated_dst) {
  if (!donated_dst.has_value()) {
    return CopyToMemorySpace(dst_memory_space);
  }
  // Copying across PjRtClients involves a copy through the host.
  if (dst_memory_space->client() == client()) {
    ABSL_ASSIGN_OR_RETURN(xla::Shape dest_shape,
                     client()->GetCopyDestinationShape(
                         on_device_shape(), memory_space(), dst_memory_space));
    if (xla::Shape::Equal().IgnoreMemorySpaceInLayout()(dest_shape,
                                                        on_device_shape())) {
      return DirectCopyToMemorySpace(dst_memory_space, std::move(donated_dst));
    }
  }
  return absl::InvalidArgumentError(
      "CopyToMemorySpace with donated_dst is only supported for direct D2D "
      "copies on CommonPjRtClient without layout changes");
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::CopyToMemorySpace(PjRtBuffer* donated_dst) {
  if (!donated_dst) {
    return absl::InvalidArgumentError("donated_dst cannot be null");
  }
  PjRtMemorySpace* dst_memory_space = donated_dst->memory_space();
  // Copying across PjRtClients involves a copy through the host.
  if (dst_memory_space->client() == client()) {
    ABSL_ASSIGN_OR_RETURN(xla::Shape dest_shape,
                     client()->GetCopyDestinationShape(
                         on_device_shape(), memory_space(), dst_memory_space));
    if (xla::Shape::Equal().IgnoreMemorySpaceInLayout()(dest_shape,
                                                        on_device_shape())) {
      return DirectCopyToMemorySpace(donated_dst);
    }
    if (!primitive_util::IsSubByteNonPredType(dest_shape.element_type())) {
      if (client()->IsOnCpu(dst_memory_space) &&
          xla::LayoutUtil::IsMonotonicWithDim0Major(dest_shape.layout()) &&
          dest_shape.layout().tiles().empty()) {
        return CopyToCpuMemorySpace(std::move(dest_shape), dst_memory_space);
      }
      if (client()->IsOnCpu(memory_space()) &&
          xla::LayoutUtil::IsMonotonicWithDim0Major(
              on_device_shape().layout()) &&
          on_device_shape().layout().tiles().empty()) {
        return CopyFromCpuToMemorySpace(std::move(dest_shape), dst_memory_space,
                                        donated_dst);
      }
    }
  }
  if (auto* other_client =
          dynamic_cast<CommonPjRtClient*>(dst_memory_space->client())) {
    return CopyToMemorySpaceFallbackThroughLiteral(dst_memory_space);
  } else {
    return CopyToMemorySpaceSyncThroughLiteral(dst_memory_space);
  }
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::CopyToMemorySpaceSyncThroughLiteral(
    PjRtMemorySpace* dst_memory_space) {
  // Copy across PjRtClients by copying through host
  ABSL_ASSIGN_OR_RETURN(std::shared_ptr<Literal> literal,
                   PjRtBuffer::ToLiteral().Await());
  absl::InlinedVector<int64_t, 4> byte_strides(
      literal->shape().dimensions().size());
  ABSL_RETURN_IF_ERROR(ShapeUtil::UnpackedByteStrides(literal->shape(),
                                                 absl::MakeSpan(byte_strides)));
  // Avoid use-after-free on `literal` due to unsequenced move and use.
  Literal* literal_pointer = literal.get();
  return dst_memory_space->client()->BufferFromHostBuffer(
      literal_pointer->untyped_data(), literal_pointer->shape().element_type(),
      literal_pointer->shape().dimensions(), byte_strides,
      PjRtClient::HostBufferSemantics::kImmutableZeroCopy,
      [literal{std::move(literal)}]() { /* frees literal */ }, dst_memory_space,
      /*device_layout=*/nullptr);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::CopyToMemorySpaceFallbackThroughLiteral(
    PjRtMemorySpace* dst_memory_space) {
  Shape shape = on_device_shape().IsToken()
                    ? on_device_shape()
                    : ShapeUtil::MakeShapeWithDescendingLayout(
                          on_device_shape().element_type(),
                          on_device_shape().dimensions());
  ABSL_ASSIGN_OR_RETURN(
      auto manager,
      dst_memory_space->client()->CreateBuffersForAsyncHostToDevice(
          {shape}, dst_memory_space));
  std::unique_ptr<PjRtBuffer> dst_buffer = manager->RetrieveBuffer(0);

  auto literal = std::make_unique<Literal>();
  Future<> d2h_future = LazyToLiteral(
      [raw_literal = literal.get(),
       shape = std::move(shape)]() -> Future<MutableLiteralBase*> {
        *raw_literal = Literal(shape);
        return Future<MutableLiteralBase*>(raw_literal);
      });
  d2h_future.OnReady(
      [manager = std::move(manager),
       literal = std::move(literal)](absl::Status status) mutable {
        if (!status.ok()) {
          manager->SetBufferError(0, status);
          return;
        }
        std::shared_ptr<PjRtClient::AsyncHostToDeviceTransferManager>
            shared_manager = std::move(manager);
        Literal* raw_literal = literal.get();
        absl::Status transfer_status = shared_manager->TransferLiteralToBuffer(
            0, *raw_literal, [literal = std::move(literal), shared_manager]() {
              // Keep `literal` and `shared_manager` alive until the H2D
              // transfer is complete.
            });
        if (!transfer_status.ok()) {
          shared_manager->SetBufferError(0, transfer_status);
        }
      });

  return dst_buffer;
}

static void ScheduleOrBypassCopyTo(
    PjRtRawBufferRef src_raw_buffer, PjRtRawBufferRef dst_raw_buffer,
    PjRtMemorySpace* dst_memory_space,
    PjRtDeviceEventRefVector definition_events,
    PjRtDeviceEventRefVector control_deps,
    PjRtDeviceEventPromiseRef definition_event_promise,
    PjRtDeviceEventPromiseRef src_usage_event_promise,
    ::tsl::AsyncValueRef<bool> allocation_event) {
  if (src_raw_buffer != dst_raw_buffer ||
      src_raw_buffer->memory_space() != dst_memory_space) {
    src_raw_buffer->ScheduleCopyTo(
        std::move(definition_events), std::move(control_deps),
        std::move(dst_raw_buffer), std::move(definition_event_promise),
        std::move(src_usage_event_promise),
        ToAllocationCallback(std::move(allocation_event)));
    return;
  }

  if (allocation_event) {
    allocation_event.SetStateConcrete();
  }
  PjRtDeviceEventSpan deps_span(definition_events);
  ScopedLauncher launcher(
      [definition_event_promise = std::move(definition_event_promise),
       src_usage_event_promise = std::move(src_usage_event_promise),
       definition_events = std::move(definition_events)]() mutable {
        absl::Status status = xla::GetErrors(definition_events);
        if (!status.ok()) {
          definition_event_promise.SetError(status);
          src_usage_event_promise.SetError(status);
          return;
        }
        definition_event_promise.SetReady();
        src_usage_event_promise.SetReady();
      },
      absl::down_cast<CommonPjRtClient*>(dst_memory_space->client())
          ->async_work_runner());
  launcher.AddDependency(deps_span);
  launcher.AddDependency(control_deps);
}

// Appends non-null events from `src_events` to `out`, skipping
// `self_usage_event` when non-null so a source donated into its own
// `CopyDestination` does not wait on itself.
static void AppendDestinationEvents(PjRtDeviceEventRefVector& out,
                                    PjRtDeviceEventRefVector src_events,
                                    const void* self_usage_event) {
  ConsumeEvents(std::move(src_events), [&](PjRtDeviceEventRef&& ev) {
    if (ev && (self_usage_event == nullptr ||
               ev.ptr().ToC().device_event != self_usage_event)) {
      out.push_back(std::move(ev));
    }
  });
}

CommonPjRtClient::CopyDestination& CommonPjRtClient::CopyDestination::operator=(
    CopyDestination&& other) {
  if (this == &other) {
    return *this;
  }
  if (definition_event_promise_) {
    std::move(*this).SetError(
        absl::CancelledError("CopyDestination destroyed before fulfillment"));
  }
  on_device_shape_ = std::move(other.on_device_shape_);
  memory_space_ = std::exchange(other.memory_space_, nullptr);
  raw_buffer_ = std::move(other.raw_buffer_);
  dependency_events_ = std::move(other.dependency_events_);
  control_deps_ = std::move(other.control_deps_);
  definition_event_promise_ = std::move(other.definition_event_promise_);
  allocation_event_ = std::move(other.allocation_event_);
  return *this;
}

CommonPjRtClient::CopyDestination::~CopyDestination() {
  if (definition_event_promise_) {
    std::move(*this).SetError(
        absl::CancelledError("CopyDestination destroyed before fulfillment"));
  }
}

void CommonPjRtClient::CopyDestination::SetError(absl::Status error) && {
  CHECK(definition_event_promise_);
  CHECK(!error.ok());
  tsl::AsyncValueRef<bool> allocation_event = std::move(allocation_event_);
  PjRtDeviceEventPromiseRef promise = std::move(definition_event_promise_);
  PjRtDeviceEventRefVector dependency_events = std::move(dependency_events_);
  PjRtDeviceEventRefVector control_deps = std::move(control_deps_);
  PjRtRawBufferRef raw_buffer = std::move(raw_buffer_);
  memory_space_ = nullptr;
  on_device_shape_.reset();
  if (allocation_event) {
    allocation_event.SetError(error);
  }
  if (raw_buffer != nullptr) {
    AppendDestinationEvents(dependency_events, std::move(control_deps),
                            /*self_usage_event=*/nullptr);
    if (!dependency_events.empty()) {
      raw_buffer.release()->DecrefAfter(std::move(dependency_events));
    } else {
      raw_buffer.reset();
    }
  }
  promise.SetError(std::move(error));
}

void CommonPjRtClient::CopySource::Reset() {
  if (!usage_event_promise_) {
    return;
  }
  // Mark the unconsumed usage event ready so subsequent donations of the
  // source buffer do not inherit a cancellation or compatibility error.
  PjRtDeviceEventPromiseRef promise = std::move(usage_event_promise_);
  on_device_shape_.reset();
  memory_space_ = nullptr;
  raw_buffer_.reset();
  definition_events_ = PjRtDeviceEventRefVector();
  promise.SetReady();
}

CommonPjRtClient::CopySource& CommonPjRtClient::CopySource::operator=(
    CopySource&& other) {
  if (this == &other) {
    return *this;
  }
  Reset();
  on_device_shape_ = std::move(other.on_device_shape_);
  memory_space_ = std::exchange(other.memory_space_, nullptr);
  raw_buffer_ = std::move(other.raw_buffer_);
  definition_events_ = std::move(other.definition_events_);
  usage_event_promise_ = std::move(other.usage_event_promise_);
  return *this;
}

CommonPjRtClient::CopySource::~CopySource() { Reset(); }

void CommonPjRtClient::CopySource::CopyTo(CopyDestination dst) && {
  CHECK(usage_event_promise_);
  CHECK(dst.definition_event_promise_);
  absl::Status status = [&]() -> absl::Status {
    CopySource src = std::move(*this);
    PjRtMemorySpace* const dst_memory_space = dst.memory_space_;
    if (dst_memory_space->client() != src.memory_space_->client()) {
      return InvalidArgument(
          "CopySource::CopyTo requires source and destination on the same "
          "CommonPjRtClient");
    }
    if (const void* const dst_definition_event =
            dst.definition_event_promise_.event().ToC().device_event;
        dst_definition_event != nullptr) {
      for (size_t i = 0; i < src.definition_events_.size(); ++i) {
        if (src.definition_events_[i].ToC().device_event ==
            dst_definition_event) {
          return InvalidArgument(
              "CopySource::CopyTo source depends on destination buffer");
        }
      }
    }
    CommonPjRtClient* const client =
        absl::down_cast<CommonPjRtClient*>(src.memory_space_->client());
    if (src.raw_buffer_ == nullptr || dst.raw_buffer_ == nullptr) {
      RecordCopyTransferEvents(*client, src.memory_space_,
                               src.usage_event_promise_, dst_memory_space,
                               dst.definition_event_promise_);
      AppendDestinationEvents(src.definition_events_,
                              std::move(dst.dependency_events_),
                              /*self_usage_event=*/nullptr);
      PjRtDeviceEventRefVector control_deps;
      AppendDestinationEvents(
          control_deps, std::move(dst.control_deps_),
          src.usage_event_promise_.event().ToC().device_event);
      dst.memory_space_ = nullptr;
      dst.on_device_shape_.reset();
      PropagateNullRawBufferError(
          client, std::move(dst.raw_buffer_), std::move(src.definition_events_),
          control_deps, std::move(dst.definition_event_promise_),
          std::move(src.usage_event_promise_),
          std::move(dst.allocation_event_));
      return absl::OkStatus();
    }
    if (dst.on_device_shape_.get() != src.on_device_shape_.get() &&
        !Shape::Equal().IgnoreMemorySpaceInLayout()(*dst.on_device_shape_,
                                                    *src.on_device_shape_)) {
      // Note: error buffers may have a default layout that differs from the
      // counterpart buffer.
      ABSL_RETURN_IF_ERROR(
          xla::GetErrors(PjRtDeviceEventSpan(src.definition_events_)));
      ABSL_RETURN_IF_ERROR(
          xla::GetErrors(PjRtDeviceEventSpan(dst.dependency_events_)));
      return InvalidArgument(
          "CopySource::CopyTo requires matching on-device shapes; source=%s, "
          "destination=%s",
          src.on_device_shape_->ToString(/*print_layout=*/true),
          dst.on_device_shape_->ToString(/*print_layout=*/true));
    }
    if (src.raw_buffer_->GetOnDeviceSizeInBytes() !=
        dst.raw_buffer_->GetOnDeviceSizeInBytes()) {
      return InvalidArgument("CopySource::CopyTo byte size mismatch: %d vs %d",
                             src.raw_buffer_->GetOnDeviceSizeInBytes(),
                             dst.raw_buffer_->GetOnDeviceSizeInBytes());
    }
    RecordCopyTransferEvents(*client, src.memory_space_,
                             src.usage_event_promise_, dst_memory_space,
                             dst.definition_event_promise_);
    AppendDestinationEvents(src.definition_events_,
                            std::move(dst.dependency_events_),
                            /*self_usage_event=*/nullptr);
    PjRtDeviceEventRefVector control_deps;
    AppendDestinationEvents(
        control_deps, std::move(dst.control_deps_),
        src.usage_event_promise_.event().ToC().device_event);
    dst.memory_space_ = nullptr;
    dst.on_device_shape_.reset();
    ScheduleOrBypassCopyTo(
        std::move(src.raw_buffer_), std::move(dst.raw_buffer_),
        dst_memory_space, std::move(src.definition_events_),
        std::move(control_deps), std::move(dst.definition_event_promise_),
        std::move(src.usage_event_promise_), std::move(dst.allocation_event_));
    return absl::OkStatus();
  }();
  if (!status.ok()) {
    std::move(dst).SetError(std::move(status));
  }
}

absl::StatusOr<
    std::pair<std::unique_ptr<PjRtBuffer>, CommonPjRtClient::CopyDestination>>
CommonPjRtClient::CreateCopyDestination(const Shape& shape,
                                        PjRtMemorySpace* memory_space,
                                        const Layout* layout) {
  tsl::profiler::TraceMe traceme("CreateCopyDestination");
  if (shape.IsTuple()) {
    return InvalidArgument(
        "Tuples are not supported in CommonPjRtClient::CreateCopyDestination");
  }
  if (memory_space == nullptr || memory_space->client() != this) {
    return absl::InvalidArgumentError(
        "Memory space is not attached to this client");
  }
  ABSL_ASSIGN_OR_RETURN(Shape device_shape,
                   MakeDefaultShapeForMemorySpace(memory_space, shape, layout));
  return CreateCopyDestination(
      std::make_shared<const Shape>(std::move(device_shape)), memory_space,
      /*donated_dst=*/std::nullopt);
}

absl::StatusOr<
    std::pair<std::unique_ptr<PjRtBuffer>, CommonPjRtClient::CopyDestination>>
CommonPjRtClient::CreateCopyDestination(PjRtBuffer* donated_dst) {
  tsl::profiler::TraceMe traceme("CreateCopyDestination_Donated");
  if (donated_dst == nullptr) {
    return absl::InvalidArgumentError("donated_dst cannot be null");
  }
  CommonPjRtBufferImpl* const common_donated_dst =
      dynamic_cast<CommonPjRtBufferImpl*>(donated_dst);
  if (common_donated_dst == nullptr) {
    return absl::InvalidArgumentError(
        "CreateCopyDestination requires a donated buffer backed by "
        "CommonPjRtBufferImpl");
  }
  if (common_donated_dst->memory_space()->client() != this) {
    return absl::InvalidArgumentError(
        "Donated buffer is not attached to this client");
  }
  return CreateCopyDestination(common_donated_dst,
                               common_donated_dst->on_device_shape_);
}

absl::StatusOr<
    std::pair<std::unique_ptr<PjRtBuffer>, CommonPjRtClient::CopyDestination>>
CommonPjRtClient::CreateCopyDestination(
    std::shared_ptr<const Shape> on_device_shape, PjRtMemorySpace* memory_space,
    std::optional<PjRtRawBufferRef> donated_dst) {
  CHECK(on_device_shape != nullptr);
  CHECK(memory_space != nullptr);
  CHECK_EQ(memory_space->client(), this);
  PjRtRawBufferRef dst_raw_buffer;
  if (donated_dst.has_value()) {
    dst_raw_buffer = *std::move(donated_dst);
    if (dst_raw_buffer != nullptr && !dst_raw_buffer->is_mutable()) {
      return InvalidArgument(
          "Cannot donate immutable buffer to CreateCopyDestination");
    }
  }
  const std::optional<std::string> debug_info = GetCurrentCopyDebugInfo(*this);
  tsl::AsyncValueRef<bool> allocation_event =
      dst_raw_buffer == nullptr
          ? CreateAllocationEventForTransfers(memory_space, debug_info)
          : tsl::AsyncValueRef<bool>();
  PjRtDeviceEventPromiseRef definition_event_promise;
  std::unique_ptr<PjRtBuffer> dst_buffer;
  ABSL_RETURN_IF_ERROR(AllocateCopyDestinationBuffer(
      this, memory_space, on_device_shape,
      FormatCopyHandleEvent(*this, "CopyDestination", debug_info),
      allocation_event, definition_event_promise, dst_raw_buffer, dst_buffer));
  return std::make_pair(
      std::move(dst_buffer),
      CopyDestination(std::move(on_device_shape), memory_space,
                      std::move(dst_raw_buffer),
                      /*dependency_events=*/{},
                      /*control_deps=*/{}, std::move(definition_event_promise),
                      std::move(allocation_event)));
}

absl::StatusOr<
    std::pair<std::unique_ptr<PjRtBuffer>, CommonPjRtClient::CopyDestination>>
CommonPjRtClient::CreateCopyDestination(
    CommonPjRtBuffer* donated_dst,
    std::shared_ptr<const Shape> on_device_shape) {
  CHECK(donated_dst != nullptr);
  CHECK(on_device_shape != nullptr);
  PjRtMemorySpace* const memory_space = donated_dst->memory_space();
  CHECK_EQ(memory_space->client(), this);

  ABSL_ASSIGN_OR_RETURN(DonatedCopyDestination dst,
                   AcquireDonatedCopyDestination(
                       this, donated_dst, on_device_shape,
                       FormatCopyHandleEvent(*this, "CopyDestination",
                                             GetCurrentCopyDebugInfo(*this))));
  return std::make_pair(std::move(dst.buffer),
                        CopyDestination(std::move(on_device_shape),
                                        memory_space, std::move(dst.raw_buffer),
                                        std::move(dst.definition_events),
                                        std::move(dst.control_deps),
                                        std::move(dst.definition_event_promise),
                                        /*allocation_event=*/{}));
}

absl::StatusOr<CommonPjRtClient::CopySource>
CommonPjRtBufferImpl::CreateCopySource() {
  tsl::profiler::TraceMe traceme("CreateCopySource");
  PjRtRawBufferRef src_raw_buffer;
  PjRtDeviceEventRefVector definition_events;
  PjRtDeviceEventPromiseRef src_usage_event_promise;
  ABSL_RETURN_IF_ERROR(AcquireCopySourceBuffer(
      this, client(),
      FormatCopyHandleEvent(*client(), "CopySource",
                            GetCurrentCopyDebugInfo(*client())),
      src_raw_buffer, definition_events, src_usage_event_promise));
  return CommonPjRtClient::CopySource(
      on_device_shape_, memory_space(), std::move(src_raw_buffer),
      std::move(definition_events), std::move(src_usage_event_promise));
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::DirectCopyToMemorySpace(
    PjRtMemorySpace* dst_memory_space,
    std::optional<PjRtRawBufferRef> donated_dst) {
  tsl::profiler::TraceMe traceme(donated_dst.has_value()
                                     ? "CopyToMemorySpace_Donated"
                                     : "CopyToMemorySpace_Direct");
  if (dst_memory_space == nullptr || dst_memory_space->client() != client()) {
    return absl::InvalidArgumentError(
        "DirectCopyToMemorySpace requires source and destination on the same "
        "CommonPjRtClient");
  }
  ABSL_ASSIGN_OR_RETURN(
      (auto [dst_buffer, dst]),
      client()->CreateCopyDestination(on_device_shape_, dst_memory_space,
                                      std::move(donated_dst)));
  ABSL_ASSIGN_OR_RETURN(CommonPjRtClient::CopySource src, CreateCopySource());
  std::move(src).CopyTo(std::move(dst));
  return std::move(dst_buffer);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::DirectCopyToMemorySpace(PjRtBuffer* donated_dst) {
  if (!donated_dst) {
    return absl::InvalidArgumentError("donated_dst cannot be null");
  }
  auto* common_donated_dst = dynamic_cast<CommonPjRtBuffer*>(donated_dst);
  if (!common_donated_dst) {
    return absl::InvalidArgumentError(
        "DirectCopyToMemorySpace requires a donated buffer backed by "
        "CommonPjRtBuffer");
  }
  PjRtMemorySpace* dst_memory_space = common_donated_dst->memory_space();
  tsl::profiler::TraceMe traceme("CopyToMemorySpace_Donated");
  if (dst_memory_space->client() != client()) {
    return absl::InvalidArgumentError(
        "DirectCopyToMemorySpace requires source and destination on the same "
        "CommonPjRtClient");
  }

  // Fast path for self-donation: if donating the buffer to itself on the same
  // memory space, transfer ownership directly without any hardware copy,
  // keeping usage events separate from definition events so a failed prior
  // reader cannot poison the returned buffer.
  if (this == common_donated_dst && memory_space() == dst_memory_space) {
    absl::StatusOr<std::unique_ptr<AbstractTrackedDeviceBuffer>>
        tracked_buffer = DonateTrackedBuffer();
    if (!tracked_buffer.ok()) {
      return InvalidArgument("Invalid buffer passed to CopyToMemorySpace: %s",
                             tracked_buffer.status().ToString());
    }
    return std::make_unique<CommonPjRtBufferImpl>(
        on_device_shape_, *std::move(tracked_buffer), dst_memory_space);
  }

  ABSL_ASSIGN_OR_RETURN(CommonPjRtClient::CopySource src, CreateCopySource());
  ABSL_ASSIGN_OR_RETURN(
      (auto [dst_buffer, dst]),
      client()->CreateCopyDestination(common_donated_dst, on_device_shape_));
  std::move(src).CopyTo(std::move(dst));
  return std::move(dst_buffer);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> CommonPjRtBufferImpl::CopySlice(
    const StridedGather& gather, const xla::Shape& dst_shape,
    PjRtMemorySpace* dst_memory_space) {
  tsl::profiler::TraceMe traceme("CommonPjRtBufferImpl::CopySlice");
  if (dst_memory_space == nullptr) {
    return absl::InvalidArgumentError("dst_memory_space cannot be null.");
  }
  ABSL_RETURN_IF_ERROR(
      ValidateSliceMemorySpaces("CopySlice", memory_space(), dst_memory_space));
  ABSL_ASSIGN_OR_RETURN(const size_t src_bytes, GetOnDeviceSizeInBytes());
  ABSL_RETURN_IF_ERROR(gather.ValidateBounds(static_cast<int64_t>(src_bytes)));
  ABSL_ASSIGN_OR_RETURN(Shape new_on_device_shape,
                   client()->MakeDefaultShapeForMemorySpace(
                       dst_memory_space, dst_shape,
                       dst_shape.has_layout() ? &dst_shape.layout() : nullptr));
  ABSL_RETURN_IF_ERROR(ValidateSliceLayouts("CopySlice", on_device_shape(),
                                       new_on_device_shape));
  ABSL_RETURN_IF_ERROR(ValidateSliceDeviceAlignment(client(), memory_space(),
                                               dst_memory_space, gather,
                                               SliceTransferKind::kGather));
  ABSL_ASSIGN_OR_RETURN(
      const int64_t dst_bytes,
      client()->GetOnDeviceBytesCount(dst_memory_space, new_on_device_shape));
  const int64_t slice_size = gather.num_chunks() * gather.chunk_size();
  if (dst_bytes != slice_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "CopySlice requires destination shape size (%d bytes) to match "
        "gather slice size (%d bytes).",
        dst_bytes, slice_size));
  }
  std::shared_ptr<const xla::Shape> shared_dst_shape =
      std::make_shared<const xla::Shape>(std::move(new_on_device_shape));
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventPromiseRef src_usage_event_promise;
  PjRtRawBufferRef src_raw_buffer;
  PjRtRawBufferRef dst_raw_buffer;
  std::unique_ptr<PjRtBuffer> dst_buffer;
  PjRtDeviceEventRefVector definition_events;
  ::tsl::AsyncValueRef<bool> allocation_event;
  ABSL_RETURN_IF_ERROR(CommonCopyToMemorySpace(
      this, dst_memory_space, shared_dst_shape, "CopySlice",
      definition_event_promise, src_usage_event_promise, src_raw_buffer,
      dst_raw_buffer, dst_buffer, definition_events, allocation_event));
  if (src_raw_buffer) {
    src_raw_buffer->ScheduleCopySliceTo(
        std::move(definition_events), gather, std::move(dst_raw_buffer),
        std::move(definition_event_promise), std::move(src_usage_event_promise),
        ToAllocationCallback(std::move(allocation_event)));
  }
  return dst_buffer;
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>> CommonPjRtBufferImpl::UpdateSlice(
    const StridedGather& gather, PjRtBuffer* slice) {
  tsl::profiler::TraceMe traceme("CommonPjRtBufferImpl::UpdateSlice");
  if (slice == nullptr) {
    return absl::InvalidArgumentError("slice cannot be null");
  }
  if (slice == this) {
    return absl::InvalidArgumentError(
        "UpdateSlice source slice cannot be the same buffer as target.");
  }
  auto* common_slice = dynamic_cast<CommonPjRtBuffer*>(slice);
  if (common_slice == nullptr) {
    return absl::InvalidArgumentError(
        "UpdateSlice requires slice to be a CommonPjRtBuffer.");
  }
  ABSL_RETURN_IF_ERROR(ValidateSliceMemorySpaces(
      "UpdateSlice", common_slice->memory_space(), memory_space()));
  ABSL_RETURN_IF_ERROR(ValidateSliceLayouts(
      "UpdateSlice", common_slice->on_device_shape(), on_device_shape()));
  ABSL_ASSIGN_OR_RETURN(const size_t dst_bytes, GetOnDeviceSizeInBytes());
  ABSL_RETURN_IF_ERROR(gather.ValidateBounds(static_cast<int64_t>(dst_bytes)));
  ABSL_RETURN_IF_ERROR(ValidateSliceDeviceAlignment(
      client(), common_slice->memory_space(), memory_space(), gather,
      SliceTransferKind::kScatter));
  ABSL_ASSIGN_OR_RETURN(const size_t slice_bytes,
                   common_slice->GetOnDeviceSizeInBytes());
  const int64_t expected_slice_size = gather.num_chunks() * gather.chunk_size();
  if (static_cast<int64_t>(slice_bytes) != expected_slice_size) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "UpdateSlice requires slice buffer size (%d bytes) to match "
        "gather slice size (%d bytes).",
        slice_bytes, expected_slice_size));
  }

  ABSL_ASSIGN_OR_RETURN(
      DonatedCopyTransfer transfer,
      AcquireDonatedCopy(common_slice, this, on_device_shape_, "UpdateSlice"));
  if (transfer.src_raw_buffer && transfer.dst_raw_buffer) {
    transfer.dst_raw_buffer->ScheduleUpdateSlice(
        std::move(transfer.definition_events), std::move(transfer.control_deps),
        gather, std::move(transfer.src_raw_buffer),
        std::move(transfer.definition_event_promise),
        std::move(transfer.src_usage_event_promise));
  }
  return std::move(transfer.dst_buffer);
}

Future<> CommonPjRtBufferImpl::LazyToLiteral(
    absl::AnyInvocable<Future<MutableLiteralBase*>() &&> generator) {
  return ToLiteralImpl(nullptr, std::move(generator));
}

Future<> CommonPjRtBufferImpl::ToLiteral(MutableLiteralBase* literal) {
  return ToLiteralImpl(literal, [] {
    return Future<MutableLiteralBase*>(
        FailedPrecondition("ToLiteral generator should never be called"));
  });
}

Future<> CommonPjRtBufferImpl::ToLiteralImpl(
    MutableLiteralBase* literal,
    absl::AnyInvocable<Future<MutableLiteralBase*>() &&> generator) {
  tsl::profiler::TraceMeProducer producer("CommonPjRtBuffer::ToLiteral",
                                          tsl::profiler::ContextType::kPjRt);
  VLOG(1) << "CommonPjRtBuffer::ToLiteral";
  auto common_client = absl::down_cast<CommonPjRtClient*>(client());
  if (!common_client->allows_recursion() && ThisThreadIsInsideHostCallback()) {
    // Because TPU is single threaded, and the host callback currently blocking
    // the TPU, we should not block on any outstanding computations because that
    // risks deadlocking the TPU.
    return Future<>(
        InvalidArgument("ToLiteral() called from inside host callback."));
  }
  auto device_shape = on_device_shape();
  absl::StatusOr<Shape> logical_shape = logical_on_device_shape();
  if (!logical_shape.ok()) {
    return Future<>(logical_shape.status());
  }

  // TODO(zhangqiaorjc): Fast path if zero device_buffer wait events.
  // Make two copies because EnqueueWorkWhenReady below needs two different
  // lifetimes.
  PjRtDeviceEventRefVector src_definition_events;

  PjRtDeviceEventPromiseRef device_promise;
  PjRtRawBufferRef raw_buffer;
  auto hold_status = AcquireScopedRawBuffer(
      [&](PjRtRawBufferRef buf_raw_buffer,
          PjRtDeviceEventRefVector definition_events)
          -> absl::StatusOr<PjRtDeviceEventRef> {
        src_definition_events = std::move(definition_events);
        if (buf_raw_buffer) {
          raw_buffer = std::move(buf_raw_buffer);
          PjRtDeviceEventRef device_event;
          ABSL_ASSIGN_OR_RETURN(std::tie(device_promise, device_event),
                           common_client->CreateLinkedEventPromise(
                               memory_space_, "ToLiteral Leaf: 0"));
          return device_event;
        }
        return PjRtDeviceEventRef();
      },
      "ToLiteral()");
  if (!hold_status.ok()) {
    return Future<>(std::move(hold_status));
  }

  auto [promise, result] = common_client->CreateLinkedUserPromise(
      memory_space(), "CommonPjRtBuffer", "ToLiteral", "ToLiteralEvent");
  if (device_promise) {
    if (common_client->event_tracking_enabled()) {
      common_client->AddEventDependencies(
          memory_space(), device_promise.event(), src_definition_events);
    }
  }

  // Wait for buffer definition events to finish before d2h dispatch.
  // D2H dispatch should be in parallel, e.g. one Execute event finish may
  // trigger multiple outputs' D2H, they should happen in different threads in
  // parallel.
  PjRtDeviceEventSpan deps_span(src_definition_events);
  xla::ExecuteWhenReady(
      deps_span, common_client->async_work_runner(),
      [common_client, shape = *std::move(logical_shape),
       device_shape = std::move(device_shape),
       src_definition_events = std::move(src_definition_events),
       raw_buffer = std::move(raw_buffer),
       device_promise = std::move(device_promise), literal,
       generator = std::move(generator), promise = std::move(promise),
       context_id = producer.GetContextId()]() mutable {
        auto copy_literal_async =
            [shape = std::move(shape), device_shape = std::move(device_shape),
             src_definition_events = std::move(src_definition_events),
             raw_buffer = std::move(raw_buffer),
             device_promise = std::move(device_promise),
             promise = std::move(promise), context_id = context_id,
             common_client](
                const absl::StatusOr<MutableLiteralBase*>& value) mutable {
              tsl::profiler::TraceMeConsumer traceme(
                  [&] {
                    return tsl::profiler::TraceMeEncode(
                        "D2H Dispatch",
                        {{"shape", shape.ToString(/*print_layout=*/true)}});
                  },
                  tsl::profiler::ContextType::kPjRt, context_id);

              // Notify all pending events with `status`.
              auto notify_all = [&](absl::Status status) {
                promise.Set(status);
                if (device_promise) {
                  device_promise.SetError(status);
                }
              };

              if (!value.ok()) {
                notify_all(value.status());
                return;
              }
              MutableLiteralBase* literal = *std::move(value);

              if (!ShapeUtil::Compatible(shape, literal->shape())) {
                notify_all(absl::InternalError(absl::StrFormat(
                    "Shape mismatch during ToLiteral conversion %s vs %s",
                    shape.ToString(), literal->shape().ToString())));
                return;
              }
              // Errors in src buffer are surfaced to user.
              for (size_t i = 0; i < src_definition_events.size(); ++i) {
                const auto& ev = src_definition_events[i];
                if (auto error = ev.GetErrorIfPresent()) {
                  notify_all(std::move(*error));
                  return;
                }
              }
              // Fast path for token shape, no need to copy in this case.
              // Already checked that the shape is compatible with the literal.
              if (shape.element_type() == TOKEN) {
                // A sanity check to ensure token buffers have no data.
                if (raw_buffer->GetOnDeviceSizeInBytes() != 0) {
                  notify_all(absl::InternalError(absl::StrFormat(
                      "Token buffer should have zero bytes, but has size %d.",
                      raw_buffer->GetOnDeviceSizeInBytes())));
                  return;
                }
                if (device_promise) {
                  device_promise.SetReady();
                }
                promise.Set();
                return;
              }
              auto ds_kind = common_client->GetDynamicShapeKind(
                  raw_buffer->memory_space()->kind_id());
              auto status_or_buffer = xla::RemoveDynamicShapeMetadataIfPresent(
                  raw_buffer, device_shape, shape, ds_kind);
              if (!status_or_buffer.ok()) {
                notify_all(status_or_buffer.status());
                return;
              }
              raw_buffer = *status_or_buffer;
              if (raw_buffer->GetHostPointer() == nullptr &&
                  common_client->ShouldDoDirectTransfer(
                      *literal, shape, raw_buffer->memory_space())) {
                tsl::profiler::TraceMe traceme([&] {
                  return tsl::profiler::TraceMeEncode(
                      "PjRtBuffer::ToLiteralZeroCopyPath",
                      {{"shape", shape.ToString(/*print_layout=*/true)}});
                });
                auto d2h_event = raw_buffer->CopyRawDeviceToHostAndReturnEvent(
                    literal->untyped_data(), 0, literal->size_bytes());
                if (!d2h_event.ok()) {
                  notify_all(d2h_event.status());
                  return;
                }
                device_promise.Set(*std::move(d2h_event));
                ScopedLauncher launcher(
                    [device_promise, promise = std::move(promise)]() mutable {
                      if (auto error =
                              device_promise.event().GetErrorIfPresent()) {
                        promise.Set(*error);
                      } else {
                        promise.Set();
                      }
                    },
                    common_client->async_work_runner());
                launcher.AddDependency(device_promise.event());
                return;
              }
              if (auto* const swap_buffer =
                      raw_buffer->down_cast<SwapRawBuffer>();
                  swap_buffer != nullptr) {
                if (std::optional<absl::Span<uint8_t>> direct =
                        swap_buffer->GetContiguousSpan(
                            /*offset=*/0,
                            swap_buffer->GetOnDeviceSizeInBytes());
                    direct.has_value()) {
                  PjRtMemorySpace* memory_space = raw_buffer->memory_space();
                  tsl::AsyncValueRef<PjRtStagingBuffer> staging_buffer =
                      PjRtStagingBuffer::Create(
                          *direct, [raw_buffer = std::move(raw_buffer),
                                    device_promise =
                                        std::move(device_promise)]() mutable {
                            raw_buffer.reset();
                            device_promise.SetReady();
                          });
                  DelinearizeWhenReady(common_client, std::move(staging_buffer),
                                       memory_space, shape, literal,
                                       std::move(promise));
                  return;
                }
              }
              if (std::shared_ptr<TransposePlan> plan =
                      raw_buffer->GetHostPointer() == nullptr
                          ? common_client->CreateChunkedTransposePlan(
                                /*is_h2d=*/false, literal->shape(),
                                /*host_byte_strides=*/std::nullopt, shape)
                          : nullptr) {
                RunPipelinedChunkedTransfer(
                    common_client, std::move(plan), shape,
                    std::move(raw_buffer), literal->untyped_data(),
                    /*sync=*/false, context_id, std::move(device_promise),
                    [promise = std::move(promise)](
                        const absl::Status& status) mutable {
                      promise.Set(status);
                    });
                return;
              }
              PjRtMemorySpace* memory_space = raw_buffer->memory_space();
              auto staging_buffer = ToStagingBuffer(
                  std::move(raw_buffer), device_promise,
                  [common_client](size_t size, PjRtMemorySpace* memory_space) {
                    return common_client->AllocateForDelinearizationAsync(
                        size, memory_space);
                  });
              DelinearizeWhenReady(common_client, std::move(staging_buffer),
                                   memory_space, shape, literal,
                                   std::move(promise));
            };

        if (literal != nullptr) {
          copy_literal_async(literal);
        } else {
          Future<MutableLiteralBase*> generated = std::move(generator)();
          if (generated.IsKnownReady()) {
            copy_literal_async(generated.Await());
          } else {
            generated.OnReady(
                *common_client->async_work_runner(),
                [copy_literal_async = std::move(copy_literal_async)](
                    const absl::StatusOr<MutableLiteralBase*>& value) mutable {
                  copy_literal_async(value);
                });
          }
        }
      });
  return result;
}

absl::StatusOr<PjRtRawBufferRef>
CommonPjRtBufferImpl::CreateRawAliasOfBuffer() {
  PjRtRawBufferRef raw_buffer;
  ABSL_RETURN_IF_ERROR(AcquireScopedRawBuffer(
      [&](PjRtRawBufferRef buf_raw_buffer,
          PjRtDeviceEventRefVector definition_events)
          -> absl::StatusOr<PjRtDeviceEventRef> {
        raw_buffer = std::move(buf_raw_buffer);
        return PjRtDeviceEventRef();
      },
      "CreateRawAliasOfBuffer()"));
  return raw_buffer;
}

static std::optional<absl::StatusOr<PjRtRawBufferRef>>
CommonPjRtBufferImpl_CreateRawAliasOfBuffer(PjRtBuffer* buffer) {
  if (auto* common_buffer = dynamic_cast<CommonPjRtBufferImpl*>(buffer)) {
    return common_buffer->CreateRawAliasOfBuffer();
  }
  return std::nullopt;
}

REGISTER_PJRT_RAW_BUFFER_FACTORY(CommonPjRtBufferImpl_CreateRawAliasOfBuffer);

absl::StatusOr<std::unique_ptr<CommonPjRtBufferImpl::ExternalReference>>
CommonPjRtBufferImpl::AcquireExternalReference() {
  if (IsSwapMemorySpace(memory_space())) {
    return absl::UnimplementedError(
        "AcquireExternalReference is not supported for swap memory space.");
  }
  // Snapshot `raw_buffer` and `definition_events` under `mu_` because
  // `ReleaseBuffer()` does not wait for `kExternalReference` holds.
  ScopedHold hold(this, ScopedHold::kExternalReference);
  PjRtRawBufferRef raw_buffer;
  absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events;
  {
    absl::MutexLock lock(mu_);

    WaitForOutstandingDonationHold();
    AcquireHoldLocked(&hold);
    if (hold.ok()) {
      raw_buffer = hold.buffer()->raw_buffer();
      absl::Span<const PjRtDeviceEventRef> events =
          hold.buffer()->definition_events();
      definition_events.assign(events.begin(), events.end());
    }
  }
  ABSL_RETURN_IF_ERROR(hold.status());

  class ScopedHoldAsExternalReference : public ExternalReference {
   public:
    ScopedHoldAsExternalReference(
        ScopedHold hold, PjRtRawBufferRef raw_buffer,
        absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events,
        PjRtMemorySpace* memory_space)
        : external_reference_(std::move(hold)),
          raw_buffer_(std::move(raw_buffer)),
          definition_events_(std::move(definition_events)),
          memory_space_(memory_space) {
      CHECK(external_reference_.type() == ScopedHold::kExternalReference);
      if (!raw_buffer_) {
        data_ptr_ = nullptr;
      } else {
        data_ptr_ = raw_buffer_->OpaqueDeviceMemoryDataPointer();
      }
    }

    absl::Status WaitUntilBufferReadyOnStream(std::intptr_t stream) override {
      auto* client =
          absl::down_cast<CommonPjRtClient*>(memory_space_->client());
      for (const PjRtDeviceEventRef& event : definition_events_) {
        if (!event) {
          continue;
        }
        ABSL_RETURN_IF_ERROR(client->raw_client()->WaitOnStream(
            memory_space_->devices()[0]->local_device_id(), event, stream));
      }
      return absl::OkStatus();
    }

    ~ScopedHoldAsExternalReference() override = default;

   private:
    ScopedHold external_reference_;
    PjRtRawBufferRef raw_buffer_;
    absl::InlinedVector<PjRtDeviceEventRef, 2> definition_events_;
    PjRtMemorySpace* memory_space_;
  };

  return std::unique_ptr<ExternalReference>(
      std::make_unique<ScopedHoldAsExternalReference>(
          std::move(hold), std::move(raw_buffer), std::move(definition_events),
          memory_space_));
}

Future<> CommonPjRtBufferImpl::CopyRawToHost(void* dst, int64_t offset,
                                             int64_t transfer_size) {
  return CopyRawToHostFuture(Future<void*>(dst), offset, transfer_size);
}

Future<> CommonPjRtBufferImpl::CopyRawToHostFuture(Future<void*> dst,
                                                   int64_t offset,
                                                   int64_t transfer_size) {
  auto buf_client = absl::down_cast<CommonPjRtClient*>(client());
  PjRtDeviceEventRefVector definition_events;
  PjRtRawBufferRef raw_buffer;
  // tsl::RCReference<tsl::IndirectAsyncValue> indirect_usage_event;
  PjRtDeviceEventPromiseRef usage_event_promise;
  PjRtDeviceEventRef usage_event;
  auto hold_status = AcquireScopedRawBuffer(
      [&](PjRtRawBufferRef buf_raw_buffer,
          PjRtDeviceEventRefVector buf_definition_events)
          -> absl::StatusOr<PjRtDeviceEventRef> {
        definition_events = std::move(buf_definition_events);
        if (buf_raw_buffer) {
          auto on_device_size = buf_raw_buffer->GetOnDeviceSizeInBytes();
          if (offset < 0 || offset > on_device_size ||
              on_device_size - offset < transfer_size) {
            return InvalidArgument(
                "Copy raw buffer called on buffer size %lld with "
                "invalid offset %lld, transfer size %lld",
                on_device_size, offset, transfer_size);
          }
          raw_buffer = std::move(buf_raw_buffer);
        }
        ABSL_ASSIGN_OR_RETURN(
            std::tie(usage_event_promise, usage_event),
            buf_client->CreateLinkedEventPromise(memory_space(), [&]() {
              const auto& current_anno = tsl::profiler::
                  ScopedMemoryDebugAnnotation::CurrentAnnotation();
              std::string op_name =
                  !current_anno.pending_op_name.empty()
                      ? absl::StrCat(" Op:", current_anno.pending_op_name)
                      : "";
              return absl::StrCat("CopyRawSubBufferToHost offset:", offset,
                                  " size:", transfer_size, op_name);
            }));
        return usage_event;
      },
      "CopyRawSubBufferToHost()");
  if (!hold_status.ok()) {
    return Future<>(std::move(hold_status));
  }

  if (buf_client->event_tracking_enabled()) {
    if (!dst.IsReady()) {
      buf_client->RegisterClientThreadWait(
          memory_space(), usage_event_promise.event(), "CopyRawToHostFuture");
    }
    buf_client->AddEventDependencies(
        memory_space(), usage_event_promise.event(), definition_events);
  }

  dst.OnReady([buf_client, transfer_size, offset,
               raw_buffer = std::move(raw_buffer),
               definition_events = std::move(definition_events),
               usage_event_promise = std::move(usage_event_promise)](
                  absl::StatusOr<void*> dst) mutable {
    if (!dst.ok()) {
      usage_event_promise.SetError(dst.status());
      return;
    }

    // We do this before the call to EnqueueWorkWhenReady because we are going
    // to std::move(definition_events) and indirect_usage_event.
    PjRtDeviceEventSpan definition_events_ref = definition_events;
    xla::ExecuteWhenReady(
        definition_events_ref, buf_client->async_work_runner(),
        [dst = *dst, transfer_size, offset, raw_buffer = std::move(raw_buffer),
         definition_events = std::move(definition_events),
         usage_event_promise = std::move(usage_event_promise)]() mutable {
          // Errors in src buffer are surfaced to user.
          for (size_t i = 0; i < definition_events.size(); ++i) {
            const auto& ev = definition_events[i];
            if (auto error = ev.GetErrorIfPresent()) {
              // Signal the usage event to unblock consumers of buffer.
              usage_event_promise.SetError(std::move(*error));
              return;
            }
          }
          auto d2h_event = raw_buffer->CopyRawDeviceToHostAndReturnEvent(
              dst, offset, transfer_size);
          if (!d2h_event.ok()) {
            usage_event_promise.SetError(d2h_event.status());
          } else {
            usage_event_promise.Set(*d2h_event);
          }
        });
  });
  return absl::down_cast<CommonPjRtClient*>(memory_space()->client())
      ->MakeTrackedReadyFuture(usage_event.ptr(), memory_space(),
                               "CommonPjRtBuffer", "CopyRawToHostFuture");
}

namespace {

// Holds the raw buffer, so the memory stays alive until the usage ends.
class CommonRawBufferUsage final : public PjRtBuffer::RawBufferUsage {
 public:
  // `usage_event_promise` is only used if `raw_buffer` is not null.
  CommonRawBufferUsage(PjRtRawBufferRef raw_buffer, Future<> defined,
                       PjRtDeviceEventPromiseRef usage_event_promise)
      : raw_buffer_(std::move(raw_buffer)),
        defined_(std::move(defined)),
        usage_event_promise_(std::move(usage_event_promise)) {}

  ~CommonRawBufferUsage() override {
    // The usage event only says that the usage is over, so it never carries an
    // error.
    if (raw_buffer_) {
      usage_event_promise_.SetReady();
    }
  }

  PjRtRawBufferRef raw_buffer() const override { return raw_buffer_; }
  Future<> defined() const override { return defined_; }

 private:
  PjRtRawBufferRef raw_buffer_;
  Future<> defined_;
  PjRtDeviceEventPromiseRef usage_event_promise_;
};

}  // namespace

absl::StatusOr<std::unique_ptr<PjRtBuffer::RawBufferUsage>>
CommonPjRtBufferImpl::AcquireRawBufferUsage() {
  if (!on_device_shape().IsArray()) {
    return InvalidArgument(
        "AcquireRawBufferUsage only supports array buffers: %s",
        on_device_shape().ToString());
  }
  ScopedHold device_buffer = GetBufferWithHold(ScopedHold::kUsage);
  if (!device_buffer.ok()) {
    return InvalidArgument(
        "AcquireRawBufferUsage called on deleted or donated buffer: %s",
        device_buffer.status().ToString());
  }
  PjRtRawBufferRef raw_buffer = device_buffer.buffer()->raw_buffer();
  Future<> defined = device_buffer.buffer()->GetReadyFuture(memory_space());
  if (!raw_buffer) {
    // A buffer without a raw buffer may be an error buffer whose error is not
    // known yet, so `defined` reports that error if there is one. There is no
    // memory to keep alive, so nothing happens when the usage ends.
    return std::make_unique<CommonRawBufferUsage>(
        /*raw_buffer=*/PjRtRawBufferRef(), defined.Map([]() -> absl::Status {
          return InvalidArgument(
              "AcquireRawBufferUsage called on a buffer without a raw buffer");
        }),
        PjRtDeviceEventPromiseRef());
  }

  CommonPjRtClient* buf_client = client();
  PjRtDeviceEventPromiseRef usage_event_promise;
  PjRtDeviceEventRef usage_event;
  ABSL_ASSIGN_OR_RETURN(std::tie(usage_event_promise, usage_event),
                   buf_client->CreateLinkedEventPromise(
                       memory_space(), "AcquireRawBufferUsage"));
  if (buf_client->event_tracking_enabled()) {
    buf_client->AddEventDependencies(
        memory_space(), usage_event_promise.event(),
        device_buffer.buffer()->definition_events());
  }
  device_buffer.ConvertUsageHold(std::move(usage_event));

  return std::make_unique<CommonRawBufferUsage>(std::move(raw_buffer),
                                                std::move(defined),
                                                std::move(usage_event_promise));
}

absl::StatusOr<Shape> CommonPjRtBufferImpl::logical_on_device_shape() {
  Shape device_shape = on_device_shape();
  if (device_shape.is_static()) {
    StripMetadataForLogicalShape(device_shape);
    return device_shape;
  }
  auto buf_client = absl::down_cast<CommonPjRtClient*>(client());
  auto output_shape = tsl::MakeConstructedAsyncValueRef<Shape>(device_shape);
  ABSL_RETURN_IF_ERROR(AcquireScopedRawBuffer(
      [&](PjRtRawBufferRef raw_buffer,
          PjRtDeviceEventRefVector definition_events)
          -> absl::StatusOr<PjRtDeviceEventRef> {
        auto ds_kind = client()->GetDynamicShapeKind(memory_space()->kind_id());
        size_t host_alignment_bytes =
            buf_client->raw_client()->GetDmaHostAlignment();
        PjRtDeviceEventSpan deps_span(definition_events);
        xla::ExecuteWhenReady(
            deps_span, buf_client->async_work_runner(),
            [definition_events = std::move(definition_events),
             raw_buffer = raw_buffer, output_shape = output_shape,
             device_shape = std::move(device_shape), ds_kind,
             host_alignment_bytes]() mutable {
              tsl::profiler::TraceMe traceme("D2H Read Shape Metadata");
              absl::Status status = xla::GetErrors(definition_events);
              if (!status.ok()) {
                output_shape.SetError(absl::InternalError(
                    absl::StrCat("Cannot read dynamic shape due to error in "
                                 "device buffer: ",
                                 status.message())));
                return;
              }
              xla::ReadDynamicShape(raw_buffer, output_shape, device_shape,
                                    ds_kind, host_alignment_bytes);
            });
        tsl::BlockUntilReady(output_shape.CopyRCRef().get());
        if (auto* error = output_shape.GetErrorIfPresent()) {
          return Internal("logical_on_device_shape failed: %s",
                          error->message());
        }

        return PjRtDeviceEventRef();
      },
      "logical_on_device_shape()"));

  return client()->UpdateLayoutForDynamicShapes(memory_space()->kind_id(),
                                                output_shape.get());
}

void CommonPjRtBufferImpl::Delete() {
  VLOG(2) << "CommonPjRtBuffer::Delete (" << this << ") with shape "
          << on_device_shape_->ToString(true);
  if (auto device_buffer = ReleaseBuffer()) {
    device_buffer.release()->Delete(memory_space_);
  }
}

bool CommonPjRtBufferImpl::IsOnCpu() const {
  return absl::down_cast<CommonPjRtClient*>(client())->IsOnCpu(memory_space());
}

CommonPjRtBufferImpl::CommonPjRtBufferImpl(
    std::shared_ptr<const Shape> on_device_shape,
    std::unique_ptr<AbstractTrackedDeviceBuffer> tracked_device_buffer,
    PjRtMemorySpace* memory_space)
    : CommonPjRtBuffer(std::move(tracked_device_buffer), memory_space),
      on_device_shape_(std::move(on_device_shape)) {}

CommonPjRtBufferImpl::~CommonPjRtBufferImpl() { Delete(); }

PjRtDevice* CommonPjRtBufferImpl::device() const {
  CHECK_EQ(memory_space_->devices().size(), 1);
  return absl::down_cast<PjRtDevice*>(memory_space_->devices()[0]);
}

CommonPjRtClient* CommonPjRtBufferImpl::client() const {
  return absl::down_cast<CommonPjRtClient*>(memory_space()->client());
}

absl::StatusOr<size_t> CommonPjRtBufferImpl::GetOnDeviceSizeInBytes() const {
  return client()->GetOnDeviceBytesCount(memory_space(), *on_device_shape_);
}

absl::StatusOr<std::unique_ptr<PjRtBuffer::ExternalReference>>
CommonPjRtBufferImpl::ReleaseDeviceMemoryOwnership(
    bool wait_for_operations_to_complete) {
  if (IsSwapMemorySpace(memory_space())) {
    return absl::UnimplementedError(
        "ReleaseDeviceMemoryOwnership is not supported for swap memory space.");
  }
  if (on_device_shape_->IsTuple()) {
    return InvalidArgument(
        "ReleaseDeviceMemoryOwnership allowed only for non-tuple");
  }
  auto device_buffer = ReleaseBuffer();
  if (device_buffer == nullptr) {
    return {nullptr};
  }

  if (wait_for_operations_to_complete) {
    ABSL_RETURN_IF_ERROR(device_buffer->BlockForOperationsToComplete(memory_space_));
  }

  class RawBufferAsExternalReference : public PjRtBuffer::ExternalReference {
   public:
    explicit RawBufferAsExternalReference(PjRtRawBufferRef raw_buffer)
        : raw_buffer_(std::move(raw_buffer)) {
      if (!raw_buffer_) {
        data_ptr_ = nullptr;
      } else {
        data_ptr_ = raw_buffer_->OpaqueDeviceMemoryDataPointer();
      }
    }

    ~RawBufferAsExternalReference() override = default;

   private:
    PjRtRawBufferRef raw_buffer_;
  };

  std::unique_ptr<PjRtBuffer::ExternalReference> ref;
  if (device_buffer) {
    ref = std::make_unique<RawBufferAsExternalReference>(
        device_buffer->raw_buffer());
  }
  return ref;
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::DonateWithControlDependency(Future<> dependency) {
  ABSL_ASSIGN_OR_RETURN(auto extra_definition_event,
                   client()->CreateDeviceEvent(memory_space(), dependency));
  absl::StatusOr<std::unique_ptr<AbstractTrackedDeviceBuffer>> tracked_buffer =
      DonateTrackedBuffer();
  if (!tracked_buffer.ok()) {
    return InvalidArgument(
        "Invalid buffer passed to DonateWithControlDependency: %s",
        tracked_buffer.status().ToString());
  }
  (*tracked_buffer)
      ->UnsafePrependDefinitionEvent(std::move(extra_definition_event));

  return std::make_unique<CommonPjRtBufferImpl>(
      on_device_shape_, std::move(*tracked_buffer), memory_space());
}

absl::StatusOr<std::unique_ptr<PjRtBuffer>>
CommonPjRtBufferImpl::DonateToExternalWrite(
    absl::FunctionRef<Future<>(PjRtRawBufferRef raw, Future<> writable)> cb) {
  if (!on_device_shape().IsArray()) {
    return InvalidArgument(
        "DonateToExternalWrite only supports array buffers: %s",
        on_device_shape().ToString());
  }
  if (client()->RequiresRuntimeShapeMetadata(on_device_shape(),
                                             memory_space())) {
    return InvalidArgument(
        "Dynamic shapes with runtime metadata are not supported in "
        "DonateToExternalWrite: %s",
        on_device_shape().ToString());
  }
  ScopedHold hold = GetBufferWithHold(ScopedHold::kDonation);
  if (!hold.ok()) {
    return InvalidArgument(
        "DonateToExternalWrite cannot donate this buffer: %s",
        hold.status().ToString());
  }
  PjRtRawBufferRef raw_buffer = hold.buffer()->raw_buffer();
  if (!raw_buffer) {
    return InvalidArgument(
        "DonateToExternalWrite called on a buffer without a raw buffer");
  }
  if (!raw_buffer->is_mutable()) {
    return InvalidArgument(
        "DonateToExternalWrite called on an immutable buffer");
  }

  CommonPjRtClient* buf_client = client();
  PjRtDeviceEventPromiseRef definition_event_promise;
  PjRtDeviceEventRef definition_event;
  ABSL_ASSIGN_OR_RETURN(std::tie(definition_event_promise, definition_event),
                   buf_client->CreateLinkedEventPromise(
                       memory_space(), "DonateToExternalWrite"));
  // The write may start once this buffer is defined and all of its readers are
  // done. Taking these events under the donation hold makes sure no new reader
  // is added afterwards. Errors on usage events are ignored so a failed reader
  // does not poison `writable` or the new buffer.
  absl::InlinedVector<PjRtDeviceEventRef, 2> def_events;
  absl::InlinedVector<PjRtDeviceEventRef, 4> pending_events;
  for (const PjRtDeviceEventRef& ev : hold.buffer()->definition_events()) {
    if (!ev) {
      continue;
    }
    PJRT_DeviceEvent_State state = ev.state();
    if (state == PJRT_DeviceEvent_State_Ready) {
      continue;
    }
    def_events.push_back(ev);
    if (state == PJRT_DeviceEvent_State_Unavailable) {
      pending_events.push_back(ev);
    }
  }
  PjRtDeviceEventRefVector usage_events =
      hold.buffer()->GetPendingUsageDeviceEvents();
  for (size_t i = 0; i < usage_events.size(); ++i) {
    pending_events.push_back(usage_events[i].CopyRef());
  }
  if (buf_client->event_tracking_enabled() && !pending_events.empty()) {
    buf_client->AddEventDependencies(
        memory_space(), definition_event_promise.event(), pending_events);
  }
  absl::InlinedVector<PjRtDeviceEventRef, 2> new_definition_events = def_events;
  new_definition_events.push_back(std::move(definition_event));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<PjRtBuffer> new_buffer,
      buf_client->DefineBuffer(on_device_shape_, memory_space(), raw_buffer,
                               std::move(new_definition_events)));
  hold.ConfirmDonation();

  auto [writable_promise, writable] = MakePromise();
  RunWhenReady(pending_events,
               [def_events = std::move(def_events),
                writable_promise = std::move(writable_promise)]() mutable {
                 writable_promise.Set(GetErrors(def_events));
               });

  Future<> write_done = cb(raw_buffer, std::move(writable));
  // Keep the memory alive and delay the new buffer's readiness until both the
  // external write and all earlier readers have finished, even if the new
  // buffer is deleted first.
  write_done.OnReady(
      [raw_buffer = std::move(raw_buffer),
       usage_events = std::move(usage_events),
       definition_event_promise =
           std::move(definition_event_promise)](absl::Status status) mutable {
        RunWhenReady(usage_events, [raw_buffer = std::move(raw_buffer),
                                    definition_event_promise =
                                        std::move(definition_event_promise),
                                    status = std::move(status)]() mutable {
          // Drop the extra reference before notifying inline waiters.
          raw_buffer.reset();
          if (!status.ok()) {
            definition_event_promise.SetError(std::move(status));
            return;
          }
          definition_event_promise.SetReady();
        });
      });
  return new_buffer;
}

Future<> CommonPjRtBufferImpl::GetReadyFuture() {
  absl::MutexLock lock(mu_);
  if (!device_buffer()) {
    return Future<>(InvalidArgument(
        "GetReadyFuture() called on deleted or donated buffer"));
  }
  if (!definition_future_) {
    auto future = device_buffer()->GetReadyFuture(memory_space());
    definition_future_ = client()->CreateProfiledFuture(
        memory_space(), "CommonPjRtBuffer", "Await", std::move(future));
  }
  return definition_future_;
}

absl::StatusOr<std::unique_ptr<PjRtClient::AsyncHostToDeviceTransferManager>>
CommonPjRtClient::CreateBuffersForAsyncHostToDevice(
    absl::Span<const PjRtClient::ShapeSpec> shape_specs,
    std::optional<absl::Span<const std::optional<Layout>>> device_layouts,
    PjRtMemorySpace* memory_space) {
  return xla::CreateAsyncHostToDeviceTransferManager(
      shape_specs, std::move(device_layouts), memory_space);
}

bool CommonPjRtClient::RequiresRuntimeShapeMetadata(
    const xla::Shape& shape,
    const PjRtMemorySpace* absl_nonnull memory_space) const {
  CHECK(memory_space != nullptr);
  PjRtDynamicShapeKind layout_kind =
      GetDynamicShapeKind(memory_space->kind_id());
  PjRtShapeAndMetadataTransferRequirements requirements =
      PjRtShapeAndMetadataTransferRequirements::Get(shape, layout_kind);
  return requirements.metadata_size > 0;
}

namespace {

std::unique_ptr<AsyncWorkRunner> MaybeWrapAsyncWorkRunner(
    PjRtRawClientInterface* raw_client) {
  if (raw_client == nullptr) {
    return nullptr;
  }
  PjRtAsyncWorkRunnerInterface* runner = raw_client->async_work_runner();
  if (runner == nullptr || runner->AsAsyncWorkRunner() != nullptr) {
    return nullptr;
  }
  class CApiAsyncWorkRunner : public AsyncWorkRunner {
   public:
    explicit CApiAsyncWorkRunner(PjRtAsyncWorkRunnerInterface* r)
        : runner_(r) {}
    void Execute(Task task) override { runner_->Execute(std::move(task)); }

   private:
    PjRtAsyncWorkRunnerInterface* runner_;
  };
  return std::make_unique<CApiAsyncWorkRunner>(runner);
}

class CApiHostMemoryAllocator final : public HostMemoryAllocator {
 public:
  explicit CApiHostMemoryAllocator(PjRtHostMemoryAllocatorInterface* alloc)
      : alloc_(alloc) {}

  absl_nullable OwnedPtr Allocate(size_t size,
                                  const AllocateOptions& options) override {
    return alloc_->Allocate(size, options);
  }

 private:
  PjRtHostMemoryAllocatorInterface* alloc_;
};

}  // namespace

CommonPjRtClient::CommonPjRtClient(CommonPjRtClientArgs args)
    : PjRtClient(std::make_unique<CommonHostMemoryForDeviceManager>(this)),
      tiled_linearizer_options_(std::move(args.tiled_linearizer_options)),
      platform_id_(args.platform_id),
      platform_name_(std::move(args.platform_name)),
      platform_version_(std::move(args.platform_version)),
      topology_(std::move(args.topology)),
      process_index_(args.process_index),
      plugin_attributes_(std::move(args.plugin_attributes)),
      kv_store_(std::move(args.kv_store)),
      raw_client_(std::move(args.raw_client)),
      owned_async_work_runner_(MaybeWrapAsyncWorkRunner(raw_client_.get())),
      async_work_runner_(
          owned_async_work_runner_ != nullptr
              ? owned_async_work_runner_.get()
              : (raw_client_ != nullptr &&
                         raw_client_->async_work_runner() != nullptr
                     ? raw_client_->async_work_runner()->AsAsyncWorkRunner()
                     : nullptr)),
      host_memory_allocator_(nullptr) {
  CHECK(topology_) << " topology is required.";
  CHECK(raw_client_ != nullptr) << "raw_client is required.";
  if (PjRtHostMemoryAllocatorInterface* alloc =
          raw_client_->GetHostMemoryAllocator();
      alloc != nullptr) {
    host_memory_allocator_ = alloc->AsHostMemoryAllocator();
    if (host_memory_allocator_ == nullptr) {
      owned_host_memory_allocator_ =
          std::make_unique<CApiHostMemoryAllocator>(alloc);
      host_memory_allocator_ = owned_host_memory_allocator_.get();
    }
  }
  if (args.throttler_options.has_value()) {
    linearize_throttler_ = std::make_unique<LinearizeThrottler>(
        host_memory_allocator_, async_work_runner(), *args.throttler_options);
  }
  auto set_bool_attr_from_plugin_attrs = [&](absl::string_view key, bool& out) {
    if (!plugin_attributes_) {
      return;
    }
    auto it = plugin_attributes_->attributes.find(key);
    if (it != plugin_attributes_->attributes.end()) {
      if (const bool* b = std::get_if<bool>(&it->second)) {
        out = *b;
      }
    }
  };
  set_bool_attr_from_plugin_attrs("allow_fallback_for_donation",
                                  allow_fallback_for_donation_);
  set_bool_attr_from_plugin_attrs("supports_two_phase_launch",
                                  supports_two_phase_launch_);
  set_bool_attr_from_plugin_attrs("supports_predetermined_error",
                                  supports_predetermined_error_);
  set_bool_attr_from_plugin_attrs("allows_recursion", allows_recursion_);
  allows_execute_recursion_ = allows_recursion_;
  set_bool_attr_from_plugin_attrs("allows_execute_recursion",
                                  allows_execute_recursion_);
  set_bool_attr_from_plugin_attrs("use_stream_based_compaction",
                                  use_stream_based_compaction_);
  set_bool_attr_from_plugin_attrs("dump_on_deserialize", dump_on_deserialize_);
  set_bool_attr_from_plugin_attrs("should_stage_host_to_device_transfers",
                                  should_stage_host_to_device_transfers_);
  set_bool_attr_from_plugin_attrs(
      "executable_compatibility_check_on_deserialization",
      executable_compatibility_check_on_deserialization_);
  set_bool_attr_from_plugin_attrs("enable_async_compilation",
                                  enable_async_compilation_);
  set_bool_attr_from_plugin_attrs("include_raw_buffer_in_ready_event",
                                  include_raw_buffer_in_ready_event_);
  if (plugin_attributes_) {
    auto it = plugin_attributes_->attributes.find("compiler_metadata_on_load");
    if (it != plugin_attributes_->attributes.end()) {
      if (const std::string* s = std::get_if<std::string>(&it->second)) {
        std::string error;
        if (!AbslParseFlag(*s, &compiler_metadata_on_load_, &error)) {
          LOG(WARNING)
              << "Ignoring plugin attribute compiler_metadata_on_load: "
              << error;
        }
      }
    }
  }
  if (plugin_attributes_) {
    auto it =
        plugin_attributes_->attributes.find("chunked_transfer_target_bytes");
    if (it != plugin_attributes_->attributes.end()) {
      if (const int64_t* v = std::get_if<int64_t>(&it->second)) {
        chunked_transfer_target_bytes_ = *v;
      }
    }
  }
}

CommonPjRtClient::~CommonPjRtClient() { raw_client_->Quiesce(); }

void CommonPjRtClient::AttachDevices(
    std::vector<std::unique_ptr<PjRtDevice>> devices,
    std::vector<std::unique_ptr<PjRtMemorySpace>> memory_spaces) {
  owned_devices_ = std::move(devices);
  owned_memory_spaces_ = std::move(memory_spaces);

  for (const std::unique_ptr<PjRtDevice>& device : owned_devices_) {
    devices_.push_back(device.get());
    CHECK(
        id_to_device_.insert({device->global_device_id(), device.get()}).second)
        << "Duplicate device id: " << device->global_device_id();

    if (device->IsAddressable()) {
      addressable_devices_.push_back(device.get());
    }
  }
  // TODO(phawkins): we don't really promise anything about the order of
  // these devices, but users may be depending on the current order. Sort into
  // device ordinal order, which is the historical order these values have
  // appeared.
  absl::c_sort(addressable_devices_,
               [](const PjRtDevice* a, const PjRtDevice* b) {
                 return a->local_device_id() < b->local_device_id();
               });

  for (const std::unique_ptr<PjRtMemorySpace>& memory_space :
       owned_memory_spaces_) {
    memory_spaces_.push_back(memory_space.get());
  }

  if (IsTpuId(platform_id()) && tsl::port::NUMAEnabled()) {
    constexpr int kMaxLinearizeThreadsPerNumaNode = 16;
    for (const PjRtDevice* device : addressable_devices_) {
      const int node = raw_client_->GetNumaNode(device->local_device_id());
      if (node < 0) {
        continue;
      }
      if (static_cast<size_t>(node) >= linearize_work_runners_.size()) {
        linearize_work_runners_.resize(static_cast<size_t>(node) + 1);
      }
      if (linearize_work_runners_[node] == nullptr) {
        tsl::ThreadOptions opts;
        opts.numa_node = node;
        const int num_threads = std::clamp(tsl::port::MaxParallelism(node), 1,
                                           kMaxLinearizeThreadsPerNumaNode);
        linearize_work_runners_[node] =
            std::make_unique<DontFlushDenormalAsyncWorkRunner>(
                MakeThreadPoolAsyncWorkRunner(
                    tsl::Env::Default(),
                    absl::StrCat("pjrt_linearize_numa_", node), num_threads,
                    opts));
      }
    }
  }
}

absl::StatusOr<PjRtDevice*> CommonPjRtClient::LookupAddressableDevice(
    xla::LocalDeviceId local_device_id) const {
  for (auto* device : addressable_devices_) {
    if (local_device_id == device->local_device_id()) {
      return device;
    }
  }
  return InvalidArgument("No matching device found for local_device_id %d",
                         local_device_id.value());
}

absl::Span<PjRtMemorySpace* const> CommonPjRtClient::memory_spaces() const {
  return memory_spaces_;
}

absl::StatusOr<std::unique_ptr<PjRtRuntimeAbiVersion>>
CommonPjRtClient::RuntimeAbiVersion() const {
  return raw_client_->RuntimeAbiVersion();
}

void CommonPjRtDevice::SetClient(PjRtClient* client) {
  CHECK(client_ == nullptr);
  CHECK(client != nullptr);
  client_ = absl::down_cast<CommonPjRtClient*>(client);
}

PjRtPlatformId CommonPjRtDevice::platform_id() const {
  CHECK(client_ != nullptr);
  return client_->platform_id();
}

absl::string_view CommonPjRtDevice::platform_name() const {
  CHECK(client_ != nullptr);
  return client_->platform_name();
}

absl::Status CommonPjRtDevice::TransferToInfeed(const LiteralSlice& literal) {
  CHECK(client_ != nullptr);
  return client_->raw_client()->TransferToInfeed(local_device_id(), literal);
}

absl::Status CommonPjRtDevice::TransferFromOutfeed(
    MutableBorrowingLiteral literal) {
  CHECK(client_ != nullptr);
  return client_->raw_client()->TransferFromOutfeed(local_device_id(), literal);
}

void CommonPjRtDevice::AttachMemorySpace(PjRtMemorySpace* memory_space,
                                         bool is_default) {
  CHECK(memory_space != nullptr);
  CHECK(client_ == memory_space->client()) << absl::StrFormat(
      "Could not attach a device to a PjRtMemorySpace owned by a different "
      "client, the device's client: %s, the memory space's client: %s.",
      client_->platform_name(), memory_space->client()->platform_name());

  memory_spaces_.push_back(memory_space);
  memory_spaces_by_id_.emplace(memory_space->kind_id(), memory_space);
  if (is_default) {
    CHECK(default_memory_space_ == nullptr)
        << "Default memory space already set to "
        << default_memory_space_->DebugString() << ".";
    default_memory_space_ = memory_space;
  }
}

absl::Span<PjRtMemorySpace* const> CommonPjRtDevice::memory_spaces() const {
  return memory_spaces_;
}

absl::StatusOr<PjRtMemorySpace*> CommonPjRtDevice::default_memory_space()
    const {
  if (default_memory_space_ != nullptr) {
    return default_memory_space_;
  }
  if (!memory_spaces_.empty()) {
    return memory_spaces_.front();
  }
  return absl::InternalError("No default memory space is set for this device.");
}

absl::StatusOr<PjRtMemorySpace*> CommonPjRtDevice::memory_space_by_kind(
    absl::string_view memory_space_kind) const {
  auto it =
      absl::c_find_if(memory_spaces_, [memory_space_kind](PjRtMemorySpace* ms) {
        return ms->kind() == memory_space_kind;
      });
  if (it != memory_spaces_.end()) {
    return *it;
  }
  return absl::InternalError(
      absl::StrCat("No memory space found (kind: ", memory_space_kind, ")"));
}

absl::StatusOr<PjRtMemorySpace*> CommonPjRtDevice::memory_space_by_kind_id(
    int id) const {
  auto it = memory_spaces_by_id_.find(id);
  if (it == memory_spaces_by_id_.end()) {
    return absl::InternalError(
        absl::StrCat("No memory space found (kind_id: ", id, ")"));
  }
  return it->second;
}

std::unique_ptr<ScopedAsyncTrackingEvent>
CommonPjRtDevice::CreateAsyncTrackingEvent(
    absl::string_view description) const {
  if (!IsAddressable()) {
    return nullptr;
  }
  CHECK(client_ != nullptr);
  return client_->raw_client()->CreateAsyncTrackingEvent(local_device_id(),
                                                         description);
}

absl::StatusOr<bool> CommonPjRtDevice::PoisonExecution(int32_t launch_id,
                                                       absl::Status error) {
  if (!IsAddressable()) {
    return FailedPrecondition(
        "PoisonExecution() is allowed only for addressable devices");
  }
  CHECK(client_ != nullptr);
  return client_->raw_client()->PoisonExecution(local_device_id(), launch_id,
                                                std::move(error));
}

absl::StatusOr<std::intptr_t>
CommonPjRtDevice::GetStreamForExternalReadyEvents() const {
  if (!IsAddressable()) {
    return FailedPrecondition(
        "GetStreamForExternalReadyEvents() is allowed only for addressable "
        "devices");
  }
  CHECK(client_ != nullptr);
  return client_->raw_client()->GetStreamForExternalReadyEvents(
      local_device_id());
}

absl::StatusOr<tsl::AllocatorStats> CommonPjRtDevice::GetAllocatorStats()
    const {
  if (!IsAddressable()) {
    return FailedPrecondition(
        "GetAllocatorStats() is allowed only for addressable devices");
  }
  CHECK(client_ != nullptr);
  return client_->raw_client()->GetAllocatorStats(local_device_id());
}

absl::Status CommonPjRtDevice::ClearMemoryStats() {
  if (!IsAddressable()) {
    return absl::FailedPreconditionError(
        "ClearMemoryStats() is allowed only for addressable devices");
  }
  CHECK(client_ != nullptr);
  return client_->raw_client()->ClearMemoryStats(local_device_id());
}

}  // namespace xla
