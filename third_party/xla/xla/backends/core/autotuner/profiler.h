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

#ifndef XLA_BACKENDS_CORE_AUTOTUNER_PROFILER_H_
#define XLA_BACKENDS_CORE_AUTOTUNER_PROFILER_H_

#include <memory>
#include <optional>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/log/check.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "xla/service/executable.h"
#include "xla/service/shaped_buffer.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {

struct ProfileOptions {
  // Padding around the buffers to check for out-of-bounds reads/writes.
  int redzone_padding_bytes = 0;
  // Whether to initialize the buffers with random data or leave them
  // uninitialized.
  bool should_init_buffers = false;
  // Maximum number of timed runs of each executable. The reported duration is
  // the mean over the executed timed runs, which reduces run-to-run noise and
  // the quantization error of the device timer. When
  // `adaptive_early_stopping` is enabled, profiler implementations may stop
  // after the first timed run when additional passes cannot plausibly change
  // candidate ranking.
  int num_timed_runs = 1;
  // Whether to allow stopping after the first timed run when a candidate
  // cannot plausibly beat the fastest candidate seen so far on the same
  // `InputBuffers`, or when the kernel is long enough that transient timing
  // noise is negligible. Set to false to run all `num_timed_runs` passes
  // unconditionally.
  bool adaptive_early_stopping = true;
  // Whether to flush the device caches before every timed run, so that the
  // executable reads its inputs from device memory. This matches production
  // workloads, where large operands such as weights are usually not cached
  // when a kernel starts.
  bool flush_caches = false;
};

struct ProfileResult {
  // The duration of the executable run.
  absl::Duration duration = absl::ZeroDuration();
  // The output buffer of the executable.
  std::optional<ScopedShapedBuffer> output_buffer = std::nullopt;
  // The scratch bytes used by the executable, if any.
  int scratch_bytes = 0;
};

struct InputBuffers {
  virtual ~InputBuffers() = default;
};

// Interface to run and profile XLA compiled executables for autotuning,
// also manages buffers for the executables.
class Profiler {
 public:
  virtual ~Profiler() = default;

  // Profiles a single executable. The executable is destroyed through
  // `DestroyExecutable` before this returns, also if profiling fails.
  virtual absl::StatusOr<ProfileResult> Profile(
      std::unique_ptr<Executable> executable) {
    absl::Cleanup destroy_executable = [this, &executable] {
      DestroyExecutable(std::move(executable));
    };
    ABSL_ASSIGN_OR_RETURN(std::unique_ptr<InputBuffers> buffers,
                     CreateInputBuffers(executable.get()));
    return Profile(executable.get(), *buffers);
  }

  // Creates Input buffers for a given executable on the device. The buffers
  // are created with the same shape as the input parameters of the executable.
  // The optional instruction which was extracted to a module to create the
  // executable, can be provided to enable operation-specific buffer
  // initialization.
  virtual absl::StatusOr<std::unique_ptr<InputBuffers>> CreateInputBuffers(
      const Executable* executable, const HloInstruction* instr = nullptr) = 0;

  // Profiles a single executable with the provided buffers. The buffers
  // must be created by calling CreateInputBuffers from the same profiler.
  virtual absl::StatusOr<ProfileResult> Profile(
      Executable* executable, const InputBuffers& buffers) = 0;

  // Check for red-zone errors i.e out-of-bounds reads/writes to InputBuffers.
  // This is a no-op if redzone padding bytes are not set in the options.
  // The buffers are refreshed if needed, so that the buffers can be reused
  // for subsequent profiling.
  virtual absl::Status CheckInputBuffers(InputBuffers& buffers) = 0;

  // Notifies the profiler that a candidate profiled with `buffers` passed all
  // correctness checks and is eligible for selection, with the given measured
  // `duration`. Profilers may use this as the competitive baseline for
  // `ProfileOptions::adaptive_early_stopping`. Candidates that fail
  // validation or are excluded from selection are never reported, so they
  // cannot cause slower valid candidates to be under-sampled.
  virtual void RecordValidatedCandidate(const InputBuffers& buffers,
                                        absl::Duration duration) {}

  // Compare the on device output buffer against the reference output buffer.
  // Returns ok if the buffers have the same content, otherwise returns an
  // error.
  virtual absl::Status CheckOutputBuffer(ScopedShapedBuffer& output,
                                         ScopedShapedBuffer& reference,
                                         float rtol) = 0;

  // Destroys an executable that was profiled by this profiler. Profilers whose
  // device can be used by several profiling threads at the same time can
  // override this to keep the teardown (e.g. unloading device code) from
  // overlapping with measurements on other threads. Must not be called while
  // holding the device lock of the profiler.
  //
  // Only executables are destroyed through the profiler. Device buffers that
  // are created for profiling (input and output buffers) are released by their
  // owners, through the allocator they were allocated from.
  virtual void DestroyExecutable(std::unique_ptr<Executable> executable) {
    executable.reset();
  }
};
}  // namespace xla

#endif  // XLA_BACKENDS_CORE_AUTOTUNER_PROFILER_H_
