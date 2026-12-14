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

#ifndef XLA_HLO_EVALUATOR_CACHING_HLO_EVALUATOR_H_
#define XLA_HLO_EVALUATOR_CACHING_HLO_EVALUATOR_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/hlo/evaluator/hlo_evaluator_interface.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/literal.h"
#include "xla/service/dynamic_dimension_inference.h"
#include "tsl/platform/fingerprint.h"

namespace xla {

// A decorator class that implements the HloEvaluatorInterface.
//
// This class is used to cache the evaluation results of an HLO computation
// given a specific set of arguments. Files are written to disk in the specified
// cache directory.
//
// There are two modes of operation: kWrite mode will evaluate the wrapped
// evaluator implementation and persist the result to disk. It returns the
// computed result as-is. kRead mode will read a previously-computed result from
// disk and return it. If the result cannot be found, it will return an error.
// The kReadAndEvaluateIfCacheMiss variant is similar but will re-compute the
// result if no cached result is found.
//
// This class is not thread-safe.
class CachingHloEvaluator : public HloEvaluatorInterface {
 public:
  enum Mode {
    // Evaluate with the wrapped evaluator and persist the result to disk.
    kWrite,
    // Read a previously evaluated result from disk. Error if not found.
    kRead,
    // Same as kRead, but fall back to wrapped evaluator in cache miss case.
    kReadAndEvaluateIfCacheMiss
  };

  CachingHloEvaluator(std::unique_ptr<HloEvaluatorInterface> wrapped,
                      std::string cache_dir, Mode mode)
      : wrapped_(std::move(wrapped)), cache_dir_(cache_dir), mode_(mode) {}

  absl::StatusOr<Literal> Evaluate(
      const HloComputation& computation,
      absl::Span<const Literal* const> args) override;

  void ResetVisitStates() override { wrapped_->ResetVisitStates(); }

  void set_dynamic_dimension_inference(
      DynamicDimensionInference* dynamic_dimension_inference) override {
    wrapped_->set_dynamic_dimension_inference(dynamic_dimension_inference);
  }

  void set_use_fast_path(bool value) override {
    wrapped_->set_use_fast_path(value);
  }

  void set_custom_call_handler(CustomCallHandler handler) override {
    wrapped_->set_custom_call_handler(std::move(handler));
  }

  void set_eval_literal_handler(EvalLiteralHandler handler) override {
    wrapped_->set_eval_literal_handler(std::move(handler));
  }

 private:
  std::unique_ptr<HloEvaluatorInterface> wrapped_;
  std::string cache_dir_;
  Mode mode_;
};

// Thread-safe byte-bounded LRU cache for pure HloEvaluator results.
class InMemoryHloEvaluatorCache {
 public:
  static constexpr size_t kDefaultMaxBytes = size_t{256} << 20;
  static constexpr size_t kDefaultMaxEntryBytes = size_t{32} << 20;

  explicit InMemoryHloEvaluatorCache(
      size_t max_bytes = kDefaultMaxBytes,
      size_t max_entry_bytes = kDefaultMaxEntryBytes)
      : max_bytes_(max_bytes), max_entry_bytes_(max_entry_bytes) {}

  InMemoryHloEvaluatorCache(const InMemoryHloEvaluatorCache&) = delete;
  InMemoryHloEvaluatorCache& operator=(const InMemoryHloEvaluatorCache&) =
      delete;

  static InMemoryHloEvaluatorCache& Global();

  std::optional<Literal> Lookup(tsl::Fprint128 key);
  void Insert(tsl::Fprint128 key, const Literal& literal);

  size_t current_bytes() const;
  size_t size() const;

 private:
  struct Entry {
    Literal literal;
    size_t bytes = 0;
    uint64_t last_used_tick = 0;
  };

  const size_t max_bytes_;
  const size_t max_entry_bytes_;
  mutable absl::Mutex mu_;
  absl::flat_hash_map<tsl::Fprint128, Entry, tsl::Fprint128Hasher> entries_
      ABSL_GUARDED_BY(mu_);
  size_t current_bytes_ ABSL_GUARDED_BY(mu_) = 0;
  // Monotonic counter stamped onto entries on lookup/insert for LRU eviction.
  uint64_t lru_clock_ ABSL_GUARDED_BY(mu_) = 0;
};

// Decorator around HloEvaluatorInterface that memoizes pure static evaluations
// in an InMemoryHloEvaluatorCache. Computations without a parent HloModule,
// side-effecting ops, custom calls, kGetDimensionSize, dynamic shapes, and
// evaluators returning std::nullopt from EvaluationCacheKey() bypass the cache.
class InMemoryCachingHloEvaluator : public HloEvaluatorInterface {
 public:
  // `wrapped` and `cache` must be non-null; `cache` must outlive this object.
  InMemoryCachingHloEvaluator(std::unique_ptr<HloEvaluatorInterface> wrapped,
                              InMemoryHloEvaluatorCache* cache)
      : wrapped_(std::move(wrapped)), cache_(cache) {}

  InMemoryCachingHloEvaluator(const InMemoryCachingHloEvaluator&) = delete;
  InMemoryCachingHloEvaluator& operator=(const InMemoryCachingHloEvaluator&) =
      delete;

  absl::StatusOr<Literal> Evaluate(
      const HloComputation& computation,
      absl::Span<const Literal* const> args) override;

  void ResetVisitStates() override { wrapped_->ResetVisitStates(); }

  void set_dynamic_dimension_inference(
      DynamicDimensionInference* dynamic_dimension_inference) override {
    wrapped_->set_dynamic_dimension_inference(dynamic_dimension_inference);
  }

  void set_use_fast_path(bool value) override {
    wrapped_->set_use_fast_path(value);
  }

  void set_custom_call_handler(CustomCallHandler handler) override {
    wrapped_->set_custom_call_handler(std::move(handler));
  }

  void set_eval_literal_handler(EvalLiteralHandler handler) override {
    wrapped_->set_eval_literal_handler(std::move(handler));
  }

 private:
  std::unique_ptr<HloEvaluatorInterface> wrapped_;
  InMemoryHloEvaluatorCache* cache_;
};

}  // namespace xla

#endif  // XLA_HLO_EVALUATOR_CACHING_HLO_EVALUATOR_H_
