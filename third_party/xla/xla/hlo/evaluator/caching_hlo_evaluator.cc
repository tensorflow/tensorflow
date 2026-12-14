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

#include "xla/hlo/evaluator/caching_hlo_evaluator.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <typeinfo>
#include <utility>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/ir/hlo_print_options.h"
#include "xla/literal.h"
#include "xla/printer.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/env.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/path.h"

namespace xla {
namespace {
absl::StatusOr<std::string> MakeCachingHloEvaluatorCacheKey(
    const HloComputation& computation, absl::Span<const Literal* const> args) {
  tsl::Fprint128 fingerprint =
      tsl::Fingerprint128(computation.ToString(HloPrintOptions::Default()));
  for (const Literal* arg : args) {
    ABSL_ASSIGN_OR_RETURN(std::string serialized,
                     arg->SerializeAsString(/*pack_pred=*/false));
    fingerprint =
        tsl::FingerprintCat128(fingerprint, tsl::Fingerprint128(serialized));
  }
  const std::array<char, 16> fingerprint_bytes =
      tsl::Fprint128ToBytes(fingerprint);
  const absl::string_view fingerprint_bytes_view(fingerprint_bytes.data(),
                                                 fingerprint_bytes.size());
  return absl::BytesToHexString(fingerprint_bytes_view);
}
}  // namespace

absl::StatusOr<Literal> CachingHloEvaluator::Evaluate(
    const HloComputation& computation, absl::Span<const Literal* const> args) {
  ABSL_ASSIGN_OR_RETURN(const std::string cache_key,
                   MakeCachingHloEvaluatorCacheKey(computation, args));
  const std::string filename =
      tsl::io::JoinPath(cache_dir_, absl::StrCat(cache_key, ".hloeval"));

  switch (mode_) {
    case Mode::kRead:
    case Mode::kReadAndEvaluateIfCacheMiss: {
      std::string serialized_literal;
      if (const absl::Status status = tsl::ReadFileToString(
              tsl::Env::Default(), filename, &serialized_literal);
          !status.ok()) {
        if (mode_ != kReadAndEvaluateIfCacheMiss) {
          return absl::NotFoundError(absl::StrCat(
              "Failed to read serialized result. ", status.message()));
        }
        LOG(INFO)
            << "Failed to read serialized result. Running wrapped evaluator. "
            << status;
        return wrapped_->Evaluate(computation, args);
      }
      return Literal::DeserializeFromString(serialized_literal,
                                            /*pack_pred=*/false);
    }
    case Mode::kWrite: {
      ABSL_ASSIGN_OR_RETURN(Literal literal, wrapped_->Evaluate(computation, args));
      ABSL_ASSIGN_OR_RETURN(const std::string serialized_literal,
                       literal.SerializeAsString(/*pack_pred=*/false));
      ABSL_RETURN_IF_ERROR(tsl::WriteStringToFile(tsl::Env::Default(), filename,
                                             serialized_literal));
      return std::move(literal);
    }
  }
  LOG(FATAL) << "Unknown mode: " << mode_
             << ". Exhaustive switch should not reach here.";
}

namespace {

size_t EstimateLiteralBytes(const Literal& literal) {
  size_t total = sizeof(Literal);
  ShapeUtil::ForEachSubshape(
      literal.shape(), [&](const Shape& subshape, const ShapeIndex& index) {
        if (subshape.IsArray()) {
          total += literal.size_bytes(index);
        }
      });
  return total;
}

tsl::Fprint128 MixBytes(tsl::Fprint128 fp, absl::string_view data) {
  return tsl::FingerprintCat128(fp, tsl::Fingerprint128(data));
}

// Hashes shape (with layout) and exact raw bytes of every array subshape.
// Returns false if any subshape is dynamic or undetermined.
bool HashLiteralExact(const Literal& literal, tsl::Fprint128& fp) {
  if (literal.shape().is_dynamic() || !literal.IsKnown()) {
    return false;
  }
  fp = MixBytes(fp, ShapeUtil::HumanStringWithLayout(literal.shape()));
  bool ok = true;
  ShapeUtil::ForEachSubshape(literal.shape(), [&](const Shape& subshape,
                                                  const ShapeIndex& index) {
    if (!ok || !subshape.IsArray()) {
      return;
    }
    const size_t size_bytes = static_cast<size_t>(literal.size_bytes(index));
    const void* data = literal.untyped_data(index);
    if (size_bytes > 0 && data == nullptr) {
      ok = false;
      return;
    }
    fp = MixBytes(
        fp, absl::string_view(static_cast<const char*>(data), size_bytes));
  });
  return ok;
}

// Walks `computation` and all reachable callees in post-order, streaming each
// computation's canonical HLO text once into HighwayHashPrinter and hashing all
// constants while preserving call-site order and multiplicity (memoized per
// HloComputation* for O(N) total work). Returns std::nullopt if any reachable
// instruction is impure, dynamic, or unhashable.
std::optional<tsl::Fprint128> CheckPurityAndHashComputation(
    const HloComputation& computation, const HloPrintOptions& print_options,
    absl::flat_hash_map<const HloComputation*, std::optional<tsl::Fprint128>>&
        memo) {
  if (auto it = memo.find(&computation); it != memo.end()) {
    return it->second;
  }
  HighwayHashPrinter printer;
  computation.Print(&printer, print_options);
  tsl::Fprint128 comp_fp = printer.ToFingerprint128();
  for (const HloInstruction* inst : computation.MakeInstructionPostOrder()) {
    if (inst->HasSideEffectNoRecurse() || inst->shape().is_dynamic() ||
        inst->opcode() == HloOpcode::kCustomCall ||
        inst->opcode() == HloOpcode::kGetDimensionSize) {
      memo.emplace(&computation, std::nullopt);
      return std::nullopt;
    }
    if (inst->opcode() == HloOpcode::kConstant) {
      const auto* constant = Cast<HloConstantInstruction>(inst);
      if (!constant->HasLiteral() ||
          !HashLiteralExact(constant->literal(), comp_fp)) {
        memo.emplace(&computation, std::nullopt);
        return std::nullopt;
      }
    }
    for (const HloComputation* callee : inst->called_computations()) {
      std::optional<tsl::Fprint128> callee_fp =
          CheckPurityAndHashComputation(*callee, print_options, memo);
      if (!callee_fp.has_value()) {
        memo.emplace(&computation, std::nullopt);
        return std::nullopt;
      }
      comp_fp = tsl::FingerprintCat128(comp_fp, *callee_fp);
    }
  }
  memo.emplace(&computation, comp_fp);
  return comp_fp;
}

std::optional<tsl::Fprint128> ComputeInMemoryCacheKey(
    const HloEvaluatorInterface& wrapped, absl::string_view evaluator_key,
    const HloComputation& computation, absl::Span<const Literal* const> args) {
  // HasSideEffectNoRecurse() may inspect GetModule()->config() for collectives
  // with channel_id; bypass detached computations safely.
  if (computation.parent() == nullptr) {
    return std::nullopt;
  }
  tsl::Fprint128 fp = tsl::Fingerprint128(typeid(wrapped).name());
  fp = MixBytes(fp, evaluator_key);
  HloPrintOptions print_options = HloPrintOptions::Canonical();
  print_options.set_print_backend_config(true);
  print_options.set_sort_backend_config(true);
  print_options.set_print_ids(false);
  print_options.set_print_original_value(false);
  print_options.set_print_subcomputation_mode(
      HloPrintOptions::PrintSubcomputationMode::kOff);
  absl::flat_hash_map<const HloComputation*, std::optional<tsl::Fprint128>>
      memo;
  std::optional<tsl::Fprint128> comp_fp =
      CheckPurityAndHashComputation(computation, print_options, memo);
  if (!comp_fp.has_value()) {
    return std::nullopt;
  }
  fp = tsl::FingerprintCat128(fp, *comp_fp);
  fp = tsl::FingerprintCat128(fp, static_cast<uint64_t>(args.size()));
  for (const Literal* arg : args) {
    if (!HashLiteralExact(*arg, fp)) {
      return std::nullopt;
    }
  }
  return fp;
}

}  // namespace

/*static*/ InMemoryHloEvaluatorCache& InMemoryHloEvaluatorCache::Global() {
  static absl::NoDestructor<InMemoryHloEvaluatorCache> kGlobalCache;
  return *kGlobalCache;
}

std::optional<Literal> InMemoryHloEvaluatorCache::Lookup(tsl::Fprint128 key) {
  absl::MutexLock lock(mu_);
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    return std::nullopt;
  }
  it->second.last_used_tick = ++lru_clock_;
  return it->second.literal.Clone();
}

void InMemoryHloEvaluatorCache::Insert(tsl::Fprint128 key,
                                       const Literal& literal) {
  const size_t entry_bytes = EstimateLiteralBytes(literal);
  if (entry_bytes > max_entry_bytes_ || entry_bytes > max_bytes_) {
    return;
  }
  Literal cloned = literal.Clone();
  absl::MutexLock lock(mu_);
  auto it = entries_.find(key);
  if (it != entries_.end()) {
    it->second.last_used_tick = ++lru_clock_;
    return;
  }
  while (!entries_.empty() && entry_bytes > max_bytes_ - current_bytes_) {
    auto victim =
        absl::c_min_element(entries_, [](const auto& a, const auto& b) {
          return a.second.last_used_tick < b.second.last_used_tick;
        });
    current_bytes_ -= victim->second.bytes;
    entries_.erase(victim);
  }
  entries_.emplace(key, Entry{std::move(cloned), entry_bytes, ++lru_clock_});
  current_bytes_ += entry_bytes;
}

size_t InMemoryHloEvaluatorCache::current_bytes() const {
  absl::MutexLock lock(mu_);
  return current_bytes_;
}

size_t InMemoryHloEvaluatorCache::size() const {
  absl::MutexLock lock(mu_);
  return entries_.size();
}

absl::StatusOr<Literal> InMemoryCachingHloEvaluator::Evaluate(
    const HloComputation& computation, absl::Span<const Literal* const> args) {
  const std::optional<std::string> evaluator_key =
      wrapped_->EvaluationCacheKey();
  if (!evaluator_key.has_value()) {
    return wrapped_->Evaluate(computation, args);
  }
  const std::optional<tsl::Fprint128> key =
      ComputeInMemoryCacheKey(*wrapped_, *evaluator_key, computation, args);
  if (!key.has_value()) {
    return wrapped_->Evaluate(computation, args);
  }
  if (std::optional<Literal> cached = cache_->Lookup(*key);
      cached.has_value()) {
    return *std::move(cached);
  }
  ABSL_ASSIGN_OR_RETURN(Literal result, wrapped_->Evaluate(computation, args));
  cache_->Insert(*key, result);
  return result;
}

}  // namespace xla
