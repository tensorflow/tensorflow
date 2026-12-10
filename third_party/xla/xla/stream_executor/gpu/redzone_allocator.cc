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

#include "xla/stream_executor/gpu/redzone_allocator.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

#include "absl/container/fixed_array.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/runtime/stream_executor_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/device_address_allocator.h"
#include "xla/stream_executor/device_address_handle.h"
#include "xla/stream_executor/gpu/gpu_kernel_registry.h"
#include "xla/stream_executor/gpu/redzone_allocator_kernel.h"
#include "xla/stream_executor/launch_dim.h"
#include "xla/stream_executor/memory_allocation.h"
#include "xla/stream_executor/stream.h"
#include "xla/stream_executor/stream_executor.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/tsl/lib/math/math_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"

namespace stream_executor {

// Rounds the value up to a multiple of the divisor by first calling CeilOfRatio
// then multiplying by the divisor. For example: RoundUpToNearest(13, 8) => 16
template <typename T>
static T RoundUpToNearest(T value, T divisor) {
  return tsl::MathUtil::CeilOfRatio(value, divisor) * divisor;
}

// The size of the redzone at the end of the user buffer is rounded up to a
// multiple of kRhsRedzoneAlign.  This simplifies the implementation a bit.
constexpr int64_t kRhsRedzoneAlign = 4;

using RedzoneCheckStatus = RedzoneAllocator::RedzoneCheckStatus;

RedzoneAllocator::RedzoneAllocator(Stream* stream,
                                   DeviceAddressAllocator* memory_allocator,
                                   int64_t memory_limit, int64_t redzone_size,
                                   uint8_t redzone_pattern)
    : device_ordinal_(stream->parent()->device_ordinal()),
      stream_(stream),
      memory_limit_(memory_limit),
      redzone_size_(RoundUpToNearest(
          redzone_size,
          static_cast<int64_t>(tsl::Allocator::kAllocatorAlignment))),
      redzone_pattern_(redzone_pattern),
      memory_allocator_(memory_allocator) {}

absl::StatusOr<DeviceAddress<uint8_t>> RedzoneAllocator::AllocateBytes(
    int64_t byte_size) {
  CHECK_GE(byte_size, 0) << "byte_size must be positive.";
  if (byte_size > GetMemoryLimitInBytes()) {
    return absl::ResourceExhaustedError(absl::StrFormat(
        "Allocating %d bytes exceeds the memory limit of %d bytes.", byte_size,
        GetMemoryLimitInBytes()));
  }

  int64_t rhs_slop = RoundUpToNearest(byte_size, kRhsRedzoneAlign) - byte_size;
  ABSL_ASSIGN_OR_RETURN(
      ScopedDeviceAddress<uint8_t> allocated_buffer,
      memory_allocator_->Allocate(device_ordinal_,
                                  byte_size + 2 * redzone_size_ + rhs_slop,
                                  /*retry_on_failure=*/false));
  allocated_bytes_excluding_redzones_ += byte_size;

  static_assert(sizeof(uint8_t) == 1, "Unexpected size");
  DeviceAddress<uint8_t> allocated_buffer_memory(*allocated_buffer);

  DeviceAddress<uint8_t> lhs_redzone =
      allocated_buffer_memory.GetSlice(0, redzone_size_);

  DeviceAddress<uint8_t> data_chunk =
      allocated_buffer_memory.GetSlice(redzone_size_, byte_size);

  // Split up the RHS redzone into two pieces:
  //  - 0 to kRhsRedzoneAlign bytes adjacent to the user buffer, followed by
  //  - redzone_size_ bytes.
  // We do this because Stream::Memset32 requires the buffer address and
  // size to be aligned to 4 bytes.
  DeviceAddress<uint8_t> rhs_redzone_slop =
      allocated_buffer_memory.GetSlice(redzone_size_ + byte_size, rhs_slop);

  DeviceAddress<uint8_t> rhs_redzone_nonslop = allocated_buffer_memory.GetSlice(
      redzone_size_ + byte_size + rhs_slop, redzone_size_);

  uint8_t pattern_arr[] = {redzone_pattern_, redzone_pattern_, redzone_pattern_,
                           redzone_pattern_};
  uint32_t pattern32;
  std::memcpy(&pattern32, pattern_arr, sizeof(pattern32));
  ABSL_RETURN_IF_ERROR(stream_->Memset32(&lhs_redzone, pattern32, redzone_size_));
  if (rhs_slop != 0) {
    ABSL_RETURN_IF_ERROR(stream_->Memcpy(&rhs_redzone_slop, &pattern32, rhs_slop));
  }
  ABSL_RETURN_IF_ERROR(
      stream_->Memset32(&rhs_redzone_nonslop, pattern32, redzone_size_));

  allocated_buffers_.emplace_back(std::move(allocated_buffer), byte_size);
  return data_chunk;
}

// Check that redzones weren't overwritten on a host.
//
// Slower, but gives a more useful error message.
static absl::StatusOr<RedzoneCheckStatus> CheckRedzoneHost(
    DeviceAddressBase redzone, DeviceAddressBase user_allocation,
    absl::string_view name, Stream* stream, uint8_t redzone_pattern) {
  uint64_t size = redzone.size();
  auto redzone_data = std::make_unique<uint8_t[]>(size);
  ABSL_RETURN_IF_ERROR(stream->Memcpy(redzone_data.get(), redzone, size));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

  std::array<uint8_t, sizeof(uint64_t)> pattern_arr;
  pattern_arr.fill(redzone_pattern);
  uint64_t pattern64;
  std::memcpy(&pattern64, pattern_arr.data(), sizeof(uint64_t));

  int64_t i;
  for (i = 0; i + 7 < size; i += sizeof(uint64_t)) {
    uint64_t rz_value = *reinterpret_cast<uint64_t*>(&redzone_data[i]);
    if (rz_value != pattern64) {
      return RedzoneCheckStatus(name, user_allocation.opaque(), i, pattern64,
                                rz_value);
    }
  }
  for (; i < size; ++i) {
    uint8_t rz_value = redzone_data[i];
    if (rz_value != redzone_pattern) {
      return RedzoneCheckStatus(name, user_allocation.opaque(), i,
                                redzone_pattern, rz_value);
    }
  }
  return RedzoneCheckStatus::OK();
}

// Run the redzone checker on the provided buffer redzone.
//
// Increment out_param if mismatch occurs.
static absl::Status RunRedzoneChecker(
    Stream* stream, const DeviceAddress<uint8_t>& redzone,
    uint8_t redzone_pattern, const DeviceAddress<uint64_t>& out_param,
    gpu::RedzoneAllocatorKernel::KernelType& comparison_kernel) {
  StreamExecutor* executor = stream->parent();

  if (redzone.size() == 0) {
    return absl::OkStatus();
  }

  int64_t num_elements = redzone.size();
  int64_t threads_per_block = std::min(
      executor->GetDeviceDescription().threads_per_block_limit(), num_elements);
  int64_t block_count =
      std::min(tsl::MathUtil::CeilOfRatio(num_elements, threads_per_block),
               RedzoneAllocator::kMaxNumThreadBlocksForKernel);

  ABSL_RETURN_IF_ERROR(comparison_kernel.Launch(
      ThreadDim(threads_per_block), BlockDim(block_count), stream, redzone,
      redzone_pattern, redzone.size(), out_param));
  return absl::OkStatus();
}

// Since we reuse the same buffer for multiple checks, we re-initialize redzone
// with a NaN pattern after a failed check.
//
// This function is blocking, since redzone failing is a rare event.
static absl::Status ReinitializeRedzone(Stream* stream,
                                        DeviceAddressBase redzone,
                                        uint8_t redzone_pattern) {
  absl::FixedArray<uint8_t> redzone_array(redzone.size());
  redzone_array.fill(redzone_pattern);
  ABSL_RETURN_IF_ERROR(
      stream->Memcpy(&redzone, redzone_array.data(), redzone.size()));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());
  return absl::OkStatus();
}

// Check redzones around the user allocation.
//
// Precondition: the memory pointed out by out_param is zeroed.
static absl::StatusOr<RedzoneCheckStatus> CheckRedzonesForBuffer(
    Stream* stream, DeviceAddressBase memory,
    const DeviceAddress<uint64_t>& out_param,
    gpu::RedzoneAllocatorKernel::KernelType& comparison_kernel,
    int64_t user_allocation_size, uint64_t redzone_size,
    uint8_t redzone_pattern) {
  int64_t rhs_slop =
      RoundUpToNearest<int64_t>(user_allocation_size, kRhsRedzoneAlign) -
      user_allocation_size;
  CHECK_EQ(memory.size(), user_allocation_size + rhs_slop + 2 * redzone_size);

  DeviceAddress<uint8_t> buffer_uint8(memory);
  DeviceAddress<uint8_t> lhs_redzone =
      buffer_uint8.GetSlice(0,
                            /*element_count=*/redzone_size);
  DeviceAddress<uint8_t> user_allocation =
      buffer_uint8.GetSlice(redzone_size,
                            /*element_count=*/user_allocation_size);
  DeviceAddress<uint8_t> rhs_redzone =
      buffer_uint8.GetSlice(redzone_size + user_allocation_size,
                            /*element_count=*/redzone_size + rhs_slop);

  ABSL_RETURN_IF_ERROR(RunRedzoneChecker(stream, lhs_redzone, redzone_pattern,
                                    out_param, comparison_kernel));
  ABSL_RETURN_IF_ERROR(RunRedzoneChecker(stream, rhs_redzone, redzone_pattern,
                                    out_param, comparison_kernel));
  int64_t result;
  CHECK_GE(out_param.size(), sizeof(result));
  ABSL_RETURN_IF_ERROR(stream->Memcpy(&result, out_param, sizeof(result)));
  ABSL_RETURN_IF_ERROR(stream->BlockHostUntilDone());

  if (result != 0) {
    ABSL_ASSIGN_OR_RETURN(RedzoneCheckStatus lhs_check,
                     CheckRedzoneHost(lhs_redzone, user_allocation, "LHS",
                                      stream, redzone_pattern));
    ABSL_ASSIGN_OR_RETURN(RedzoneCheckStatus rhs_check,
                     CheckRedzoneHost(rhs_redzone, user_allocation, "RHS",
                                      stream, redzone_pattern));

    CHECK(!lhs_check.ok() || !rhs_check.ok())
        << "Mismatched results with host and device comparison";

    ABSL_RETURN_IF_ERROR(ReinitializeRedzone(stream, lhs_redzone, redzone_pattern));
    ABSL_RETURN_IF_ERROR(ReinitializeRedzone(stream, rhs_redzone, redzone_pattern));
    return !lhs_check.ok() ? lhs_check : rhs_check;
  }

  return RedzoneCheckStatus::OK();
}

absl::StatusOr<DeviceAddressBase> RedzoneAllocator::CreateBuffer(
    const xla::Shape& shape, bool initialize_buffers, int64_t& rng_state) {
  ABSL_ASSIGN_OR_RETURN(stream_executor::DeviceAddressBase buffer,
                   AllocateBytes(xla::ShapeUtil::ByteSizeOf(shape)));
  if (initialize_buffers) {
    xla::gpu::InitializeBuffer(stream(), shape.element_type(), &rng_state,
                               buffer);
  }
  return buffer;
}

absl::StatusOr<RedzoneCheckStatus> RedzoneAllocator::CheckRedzones() const {
  // Nothing to check. This also avoids freeing the pinned out-param below
  // while its async MemZero is still pending on the stream; see
  // https://github.com/openxla/xla/issues/46093.
  if (allocated_buffers_.empty()) {
    return RedzoneCheckStatus::OK();
  }

  StreamExecutor* executor = stream_->parent();

  ABSL_ASSIGN_OR_RETURN(auto kernel,
                   gpu::GpuKernelRegistry::GetGlobalRegistry()
                       .LoadKernel<gpu::RedzoneAllocatorKernel>(executor));

  ABSL_ASSIGN_OR_RETURN(std::unique_ptr<MemoryAllocation> allocation,
                   executor->HostMemoryAllocate(sizeof(uint64_t)));
  DeviceAddressBase out_param_addr = allocation->address();
  ABSL_RETURN_IF_ERROR(stream_->MemZero(&out_param_addr, sizeof(uint64_t)));

  for (const auto& buf_and_size : allocated_buffers_) {
    ABSL_ASSIGN_OR_RETURN(RedzoneCheckStatus redzone_status,
                     CheckRedzonesForBuffer(
                         stream_, *buf_and_size.first,
                         DeviceAddress<uint64_t>(out_param_addr), kernel,
                         buf_and_size.second, redzone_size_, redzone_pattern_));
    if (!redzone_status.ok()) {
      return redzone_status;
    }
  }

  return RedzoneCheckStatus::OK();
}

std::string RedzoneCheckStatus::RedzoneFailureMsg() const {
  return absl::StrFormat(
      "Redzone mismatch in %s redzone of buffer %p at offset %d; "
      "expected %08x but was %08x.",
      buffer_name, user_buffer_address, offset, expected_value, actual_value);
}

RedzoneDeviceAddressAllocator::RedzoneDeviceAddressAllocator(
    Stream* stream, DeviceAddressAllocator* underlying, int64_t redzone_size,
    int64_t memory_limit)
    : DeviceAddressAllocator(underlying->platform()),
      underlying_(underlying),
      rz_alloc_(stream, underlying, memory_limit, redzone_size) {}

absl::StatusOr<ScopedDeviceAddress<uint8_t>>
RedzoneDeviceAddressAllocator::Allocate(int device_ordinal, uint64_t size,
                                        bool /*retry_on_failure*/,
                                        int64_t /*memory_space*/) {
  ABSL_ASSIGN_OR_RETURN(DeviceAddress<uint8_t> ptr,
                   rz_alloc_.AllocateBytes(static_cast<int64_t>(size)));
  return ScopedDeviceAddress<uint8_t>(ptr, device_ordinal, this);
}

absl::Status RedzoneDeviceAddressAllocator::Deallocate(
    int /*device_ordinal*/, DeviceAddressBase /*mem*/) {
  // rz_alloc_ owns all memory; it is freed when this object is destroyed.
  return absl::OkStatus();
}

absl::StatusOr<Stream*> RedzoneDeviceAddressAllocator::GetStream(
    int device_ordinal) {
  return underlying_->GetStream(device_ordinal);
}

}  // namespace stream_executor
