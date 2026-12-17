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

#ifndef XLA_BACKENDS_CPU_RUNTIME_PARALLEL_FOR_RUNNER_H_
#define XLA_BACKENDS_CPU_RUNTIME_PARALLEL_FOR_RUNNER_H_

#include <cstddef>

#include "absl/functional/function_ref.h"
#include "tsl/platform/denormal.h"

namespace xla::cpu {

// Backend-agnostic fork-join parallel execution hook that callers can inject
// into XLA:CPU to execute intra-op work on an externally managed thread pool.
//
// Worker threads are expected to flush denormals by default (matching XLA's
// `xla_cpu_ftz` default); XLA wraps the runner when `xla_cpu_ftz` is disabled.
class ParallelForRunner {
 public:
  virtual ~ParallelForRunner() = default;

  // Returns the total number of threads participating in ParallelFor
  // (workers + caller). Must be >= 1.
  virtual int NumThreads() const = 0;

  // Runs `fn(task, worker_id)` for every `task` in `[0, num_tasks)`
  // synchronously (returns only after all tasks have completed), where
  // `worker_id` is a dense worker index in `[0, NumThreads())`.
  // `num_tasks == 0` is a no-op and `num_tasks == 1` runs inline on the
  // caller thread. Must be safe to call concurrently from multiple host
  // threads and re-entrantly from workers.
  virtual void ParallelFor(
      size_t num_tasks,
      absl::FunctionRef<void(size_t task, size_t worker_id)> fn) = 0;
};

// Wraps a ParallelForRunner so that every task executes with denormal flushing
// disabled (`ScopedDontFlushDenormal`).
class DontFlushDenormalParallelForRunner final : public ParallelForRunner {
 public:
  explicit DontFlushDenormalParallelForRunner(ParallelForRunner* inner)
      : inner_(inner) {}

  int NumThreads() const override { return inner_->NumThreads(); }

  void ParallelFor(
      size_t num_tasks,
      absl::FunctionRef<void(size_t task, size_t worker_id)> fn) override {
    inner_->ParallelFor(num_tasks, [&](size_t task, size_t worker_id) {
      tsl::port::ScopedDontFlushDenormal dont_flush;
      fn(task, worker_id);
    });
  }

 private:
  ParallelForRunner* inner_;
};

}  // namespace xla::cpu

#endif  // XLA_BACKENDS_CPU_RUNTIME_PARALLEL_FOR_RUNNER_H_
