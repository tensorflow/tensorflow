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

#ifndef XLA_UTIL_SPLIT_PROTO_SPLIT_GPU_EXECUTABLE_WRITER_H_
#define XLA_UTIL_SPLIT_PROTO_SPLIT_GPU_EXECUTABLE_WRITER_H_

#include <cstddef>
#include <memory>

#include "absl/status/status.h"
#include "riegeli/bytes/writer.h"
#include "xla/backends/gpu/executable/gpu_executable.pb.h"

namespace xla {

// Default upper bound (256 MiB) on serialized `thunks` bytes per merge record
// before `WriteSplitGpuExecutable` splits `thunks` across multiple records.
inline constexpr size_t kDefaultMaxThunkChunkBytes = 256ULL << 20;

// Serializes `executable` into `writer` using the split proto format.
// This supports serializing protos bigger than 2GiB, unlike regular proto
// serialization.
absl::Status WriteSplitGpuExecutable(gpu::GpuExecutableProto executable,
                                     std::unique_ptr<riegeli::Writer> writer);

// Same as above, allowing callers/tests to override the thunk chunking
// threshold in bytes (`max_thunk_chunk_bytes` must be positive).
absl::Status WriteSplitGpuExecutable(gpu::GpuExecutableProto executable,
                                     std::unique_ptr<riegeli::Writer> writer,
                                     size_t max_thunk_chunk_bytes);

}  // namespace xla

#endif  // XLA_UTIL_SPLIT_PROTO_SPLIT_GPU_EXECUTABLE_WRITER_H_
