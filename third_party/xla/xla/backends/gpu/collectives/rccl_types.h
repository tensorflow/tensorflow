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

#ifndef XLA_BACKENDS_GPU_COLLECTIVES_RCCL_TYPES_H_
#define XLA_BACKENDS_GPU_COLLECTIVES_RCCL_TYPES_H_

#include <cstddef>

#include "absl/base/thread_annotations.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "rocm/include/rccl/rccl.h"
#include "xla/core/collectives/reduction_kind.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Communicator state shared with objects whose cleanup calls into the
// communicator (e.g. RcclSymmetricMemory window deregistration). `comm` is
// reset to nullptr once the communicator is aborted or destroyed.
struct RcclCommState {
  explicit RcclCommState(ncclComm_t comm) : comm(comm) {}

  ncclComm_t comm ABSL_GUARDED_BY(mutex);

  // Guards `comm` against concurrent reads (e.g. ToString(), platform_comm())
  // and abort/destroy/deregistration races (including on blocking communicators
  // that have no single-threaded executor).
  absl::Mutex mutex;
};

//===----------------------------------------------------------------------===//
// Conversions between XLA and RCCL data types
//===----------------------------------------------------------------------===//

size_t ToNcclCount(PrimitiveType dtype, size_t count);

absl::StatusOr<ncclDataType_t> ToNcclDataType(
    PrimitiveType dtype, bool is_reduction_op,
    stream_executor::RocmComputeCapability cc);

ncclRedOp_t ToNcclReduction(ReductionKind kind);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_COLLECTIVES_RCCL_TYPES_H_
