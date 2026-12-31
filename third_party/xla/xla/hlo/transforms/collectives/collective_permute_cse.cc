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

#include "xla/hlo/transforms/collectives/collective_permute_cse.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/pass/hlo_pass_registry.h"
#include "xla/literal_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/errors.h"
#include "xla/xla_data.pb.h"

namespace xla {

static bool IsContained(const HloInstruction* large_slice,
                        const HloInstruction* small_slice) {
  for (int64_t i = 0; i < large_slice->slice_starts().size(); ++i) {
    if (large_slice->slice_strides()[i] != small_slice->slice_strides()[i]) {
      return false;
    }
    int64_t l_start = large_slice->slice_starts()[i];
    int64_t s_start = small_slice->slice_starts()[i];
    int64_t stride = large_slice->slice_strides()[i];
    if (s_start < l_start || (s_start - l_start) % stride != 0) {
      return false;
    }
    int64_t new_start = (s_start - l_start) / stride;
    int64_t n_l = large_slice->shape().dimensions(i);
    int64_t n_s = small_slice->shape().dimensions(i);
    if (new_start + n_s > n_l) {
      return false;
    }
  }
  return true;
}

static absl::Status RemoveControlDependencies(
    HloInstruction* small, HloInstruction* large,
    HloReachabilityMap* reachability) {
  CHECK(reachability != nullptr);
  std::vector<HloInstruction*> preds_to_remove;
  for (HloInstruction* pred : large->control_predecessors()) {
    if (pred == small || reachability->IsReachable(small, pred)) {
      preds_to_remove.push_back(pred);
    }
  }
  for (HloInstruction* pred : preds_to_remove) {
    ABSL_RETURN_IF_ERROR(pred->RemoveControlDependencyTo(large));
  }
  return absl::OkStatus();
}

// The window of a root array that a permute's operand reads: the operand
// itself, or a chain of unit-stride slices below it composed into one window
// on the array at the bottom of the chain.
struct PermuteWindow {
  HloInstruction* root;
  std::vector<int64_t> starts;
  std::vector<int64_t> limits;

  int64_t rank() const { return starts.size(); }
  int64_t size(int64_t dim) const { return limits[dim] - starts[dim]; }
  bool IsWholeRoot() const {
    for (int64_t i = 0; i < rank(); ++i) {
      if (starts[i] != 0 || limits[i] != root->shape().dimensions(i)) {
        return false;
      }
    }
    return true;
  }
};

static bool IsUnitStrideSlice(const HloInstruction* inst) {
  if (inst->opcode() != HloOpcode::kSlice) {
    return false;
  }
  for (int64_t stride : inst->slice_strides()) {
    if (stride != 1) {
      return false;
    }
  }
  return true;
}

// Advances `w` through the unit-stride slices at its root.
static void PeelSlices(PermuteWindow* w) {
  while (IsUnitStrideSlice(w->root)) {
    for (int64_t i = 0; i < w->rank(); ++i) {
      w->starts[i] += w->root->slice_starts()[i];
      w->limits[i] += w->root->slice_starts()[i];
    }
    w->root = w->root->mutable_operand(0);
  }
}

static PermuteWindow ResolveWindow(HloInstruction* operand) {
  PermuteWindow w;
  w.root = operand;
  w.starts.assign(operand->shape().dimensions().size(), 0);
  w.limits.assign(operand->shape().dimensions().begin(),
                  operand->shape().dimensions().end());
  PeelSlices(&w);
  return w;
}

// Advances `w` through static concatenates when one operand holds the whole
// window, and through the unit-stride slices behind each such operand.
static void PeelConcatenates(PermuteWindow* w) {
  while (w->root->opcode() == HloOpcode::kConcatenate &&
         !w->root->shape().is_dynamic()) {
    const int64_t dim = w->root->concatenate_dimension();
    int64_t offset = 0;
    HloInstruction* matched = nullptr;
    for (HloInstruction* operand : w->root->operands()) {
      const int64_t size = operand->shape().dimensions(dim);
      if (w->starts[dim] >= offset && w->limits[dim] <= offset + size) {
        w->starts[dim] -= offset;
        w->limits[dim] -= offset;
        matched = operand;
        break;
      }
      offset += size;
    }
    if (matched == nullptr) {
      return;
    }
    w->root = matched;
    PeelSlices(w);
  }
}

// Returns true if `permute`'s operand depends on `other`, lazily building
// `reachability` for `computation`.
static bool PermuteDependsOn(
    const HloInstruction* permute, const HloInstruction* other,
    const HloComputation* computation,
    std::unique_ptr<HloReachabilityMap>* reachability) {
  if (*reachability == nullptr) {
    *reachability = HloReachabilityMap::Build(computation);
  }
  return (*reachability)->IsReachable(other, permute->operand(0));
}

// Cap the constant predicate table so large target ids in an unconfigured
// module cannot materialize a huge literal.
constexpr int64_t kMaxSubsetMaskTableSize = 1 << 16;

static bool HasValidMaskTargets(
    const std::vector<std::pair<int64_t, int64_t>>& pairs) {
  for (const std::pair<int64_t, int64_t>& pair : pairs) {
    if (pair.second < 0 || pair.second > kMaxSubsetMaskTableSize - 2) {
      return false;
    }
  }
  return true;
}

// Returns `value` zeroed on the participants that `small` does not target, as
// the result of `small` is.
static HloInstruction* MaskSubsetPermuteTargets(HloComputation* computation,
                                                HloInstruction* value,
                                                const HloInstruction* small) {
  // Whether `small` targets a participant, indexed by participant id. The table
  // ends with a false entry past the last target: dynamic-slice clamps its
  // index, so every later participant reads that entry.
  int64_t table_size = 1;
  for (const std::pair<int64_t, int64_t>& pair : small->source_target_pairs()) {
    CHECK_GE(pair.second, 0);
    CHECK_LE(pair.second, kMaxSubsetMaskTableSize - 2);
    table_size = std::max(table_size, pair.second + 2);
  }
  absl::InlinedVector<bool, 8> is_target(table_size, false);
  for (const std::pair<int64_t, int64_t>& pair : small->source_target_pairs()) {
    is_target[pair.second] = true;
  }
  HloInstruction* participant_id = computation->AddInstruction(
      small->channel_id().has_value() ? HloInstruction::CreatePartitionId()
                                      : HloInstruction::CreateReplicaId());
  HloInstruction* table = computation->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::CreateR1<bool>(is_target)));
  HloInstruction* entry =
      computation->AddInstruction(HloInstruction::CreateDynamicSlice(
          ShapeUtil::MakeShape(PRED, {1}), table, {participant_id}, {1}));
  HloInstruction* is_small_target = computation->AddInstruction(
      HloInstruction::CreateReshape(ShapeUtil::MakeShape(PRED, {}), entry));
  const Shape& shape = value->shape();
  HloInstruction* pred =
      computation->AddInstruction(HloInstruction::CreateBroadcast(
          ShapeUtil::ChangeElementType(shape, PRED), is_small_target, {}));
  HloInstruction* zero = computation->AddInstruction(
      HloInstruction::CreateConstant(LiteralUtil::Zero(shape.element_type())));
  HloInstruction* zeros = computation->AddInstruction(
      HloInstruction::CreateBroadcast(shape, zero, {}));
  return computation->AddInstruction(HloInstruction::CreateTernary(
      shape, HloOpcode::kSelect, pred, value, zeros));
}

static bool Contains(const PermuteWindow& large, const PermuteWindow& small) {
  for (int64_t i = 0; i < large.rank(); ++i) {
    if (small.starts[i] < large.starts[i] ||
        small.limits[i] > large.limits[i]) {
      return false;
    }
  }
  return true;
}

// The single dimension in which two windows of one root differ, when their
// intervals in it touch or overlap, so that the union of the two windows is
// again a window and moves no element that neither of them moved.
static std::optional<int64_t> UnionDim(const PermuteWindow& a,
                                       const PermuteWindow& b) {
  std::optional<int64_t> dim;
  for (int64_t i = 0; i < a.rank(); ++i) {
    if (a.starts[i] == b.starts[i] && a.limits[i] == b.limits[i]) {
      continue;
    }
    if (dim.has_value()) {
      return std::nullopt;
    }
    if (a.starts[i] > b.limits[i] || b.starts[i] > a.limits[i]) {
      return std::nullopt;
    }
    dim = i;
  }
  return dim;
}

static Shape WindowShape(const PermuteWindow& w) {
  std::vector<int64_t> dims(w.rank());
  for (int64_t i = 0; i < w.rank(); ++i) {
    dims[i] = w.size(i);
  }
  Shape shape = ShapeUtil::MakeShape(w.root->shape().element_type(), dims);
  if (w.root->shape().has_layout()) {
    *shape.mutable_layout() = w.root->shape().layout();
  }
  return shape;
}

// `inner`, a window of the root, as a slice of `value`, which holds the
// window `outer` of the same root.
static HloInstruction* SliceOfWindow(HloComputation* computation,
                                     HloInstruction* value,
                                     const PermuteWindow& outer,
                                     const PermuteWindow& inner,
                                     const Shape& shape) {
  std::vector<int64_t> starts(outer.rank()), limits(outer.rank()),
      strides(outer.rank(), 1);
  for (int64_t i = 0; i < outer.rank(); ++i) {
    starts[i] = inner.starts[i] - outer.starts[i];
    limits[i] = starts[i] + inner.size(i);
  }
  return computation->AddInstruction(
      HloInstruction::CreateSlice(shape, value, starts, limits, strides));
}

static bool IsPlainPermute(const HloInstruction* permute) {
  return permute->operand_count() == 1 && permute->shape().IsArray() &&
         ShapeUtil::Compatible(permute->shape(), permute->operand(0)->shape());
}

// If the operand of `small` is the operand of `large`, a slice of it, or a
// window of the same array inside the window that `large` sends, returns the
// corresponding part of the result of `large`: `large` itself or a new slice
// of it. Returns nullptr otherwise. If `resolve_concatenates`, windows are
// also resolved through concatenates. The source-target pairs are not
// compared; for equal pairs the returned value is the result of `small`.
static HloInstruction* ReuseLargerPermute(
    HloComputation* computation, HloInstruction* large, HloInstruction* small,
    bool resolve_concatenates,
    std::unique_ptr<HloReachabilityMap>* reachability) {
  // `small` is removed once `large` stands in for it, which cannot keep the
  // order that control dependencies of `small` ask for. A control dependency
  // of `large` on `small` is the exception: it is dropped before the removal.
  if (!small->control_predecessors().empty()) {
    return nullptr;
  }
  for (const HloInstruction* successor : small->control_successors()) {
    if (successor != large) {
      return nullptr;
    }
  }
  HloInstruction* large_operand = large->mutable_operand(0);
  HloInstruction* small_operand = small->mutable_operand(0);
  if (small_operand == large_operand) {
    return large;
  }
  if (small_operand->opcode() == HloOpcode::kSlice) {
    if (small_operand->operand(0) == large_operand) {
      return computation->AddInstruction(
          small_operand->CloneWithNewOperands(small->shape(), {large}));
    }
    if (large_operand->opcode() == HloOpcode::kSlice &&
        large_operand->operand(0) == small_operand->operand(0) &&
        IsContained(large_operand, small_operand)) {
      // Both operands are slices of the same array: the bounds of the small
      // slice are relative to that array rather than to the operand of
      // `large`.
      std::vector<int64_t> new_starts, new_limits, new_strides;
      for (int64_t i = 0; i < small_operand->slice_starts().size(); ++i) {
        new_starts.push_back((small_operand->slice_starts()[i] -
                              large_operand->slice_starts()[i]) /
                             large_operand->slice_strides()[i]);
        new_limits.push_back(new_starts.back() +
                             small_operand->shape().dimensions(i));
        new_strides.push_back(1);
      }
      return computation->AddInstruction(HloInstruction::CreateSlice(
          small->shape(), large, new_starts, new_limits, new_strides));
    }
  }

  // The operands are not one slice of the same value, but may read windows of
  // the same array through chains of slices.
  if (!IsPlainPermute(large) || !IsPlainPermute(small)) {
    return nullptr;
  }
  PermuteWindow window_large = ResolveWindow(large_operand);
  PermuteWindow window_small = ResolveWindow(small_operand);
  // The windows may still be windows of one array behind concatenates.
  const bool peeled_concat =
      resolve_concatenates && window_large.root != window_small.root;
  if (peeled_concat) {
    PeelConcatenates(&window_large);
    PeelConcatenates(&window_small);
  }
  if (window_large.root != window_small.root ||
      !window_large.root->shape().IsArray() ||
      !Contains(window_large, window_small)) {
    return nullptr;
  }
  // A concatenate that was looked through may read `small`, in which case
  // reusing `large` for it would form a cycle.
  if (peeled_concat &&
      PermuteDependsOn(large, small, computation, reachability)) {
    return nullptr;
  }
  if (window_small.starts == window_large.starts &&
      ShapeUtil::Compatible(small->shape(), large->shape())) {
    return large;
  }
  return SliceOfWindow(computation, large, window_large, window_small,
                       small->shape());
}

// Recognizes FastTwoSum and Knuth TwoSum (hi, lo) instruction pairs emitted by
// 64-bit floating-point emulation.
static bool IsTwoSumPair(const HloInstruction* hi, const HloInstruction* lo) {
  if (hi->opcode() != HloOpcode::kAdd) {
    return false;
  }
  const HloInstruction* lhs = hi->operand(0);
  const HloInstruction* rhs = hi->operand(1);
  // FastTwoSum: hi = add(lhs, rhs), rhs_virtual = subtract(hi, lhs),
  // lo = subtract(rhs, rhs_virtual).
  if (lo->opcode() == HloOpcode::kSubtract) {
    const HloInstruction* rhs_virtual = lo->operand(1);
    if (lo->operand(0) == rhs &&
        rhs_virtual->opcode() == HloOpcode::kSubtract &&
        rhs_virtual->operand(0) == hi && rhs_virtual->operand(1) == lhs) {
      return true;
    }
  }
  // Knuth TwoSum: hi = add(lhs, rhs), rhs_virtual = subtract(hi, lhs),
  // lhs_virtual = subtract(hi, rhs_virtual),
  // lo = add(subtract(lhs, lhs_virtual), subtract(rhs, rhs_virtual)).
  if (lo->opcode() == HloOpcode::kAdd) {
    const HloInstruction* lhs_error = lo->operand(0);
    const HloInstruction* rhs_error = lo->operand(1);
    if (lhs_error->opcode() == HloOpcode::kSubtract &&
        rhs_error->opcode() == HloOpcode::kSubtract &&
        lhs_error->operand(0) == lhs && rhs_error->operand(0) == rhs) {
      const HloInstruction* lhs_virtual = lhs_error->operand(1);
      const HloInstruction* rhs_virtual = rhs_error->operand(1);
      if (rhs_virtual->opcode() == HloOpcode::kSubtract &&
          rhs_virtual->operand(0) == hi && rhs_virtual->operand(1) == lhs &&
          lhs_virtual->opcode() == HloOpcode::kSubtract &&
          lhs_virtual->operand(0) == hi &&
          lhs_virtual->operand(1) == rhs_virtual) {
        return true;
      }
    }
  }
  return false;
}

// Recognizes two unit-stride slices of the same array that extract its two
// halves along dimension 0 (such as the slices left when an earlier pair of
// (hi, lo) collective-permutes was fused).
static bool IsPairedHalfSlice(const HloInstruction* a,
                              const HloInstruction* b) {
  if (a->opcode() != HloOpcode::kSlice || b->opcode() != HloOpcode::kSlice ||
      a->operand(0) != b->operand(0) || a->shape().dimensions().empty()) {
    return false;
  }
  const Shape& src_shape = a->operand(0)->shape();
  if (src_shape.dimensions(0) % 2 != 0) {
    return false;
  }
  int64_t half = src_shape.dimensions(0) / 2;
  if (std::abs(a->slice_starts(0) - b->slice_starts(0)) != half ||
      a->slice_limits(0) - a->slice_starts(0) !=
          b->slice_limits(0) - b->slice_starts(0) ||
      a->slice_strides(0) != 1 || b->slice_strides(0) != 1) {
    return false;
  }
  for (int64_t d = 1; d < src_shape.dimensions().size(); ++d) {
    if (a->slice_starts(d) != b->slice_starts(d) ||
        a->slice_limits(d) != b->slice_limits(d) || a->slice_strides(d) != 1 ||
        b->slice_strides(d) != 1) {
      return false;
    }
  }
  return true;
}

struct PairedRootCache {
  // Memoized ArePairedRoots results for the current computation state; cleared
  // whenever a fusion mutates the computation.
  absl::flat_hash_map<std::pair<const HloInstruction*, const HloInstruction*>,
                      bool>
      instructions;
  // Memoized layout-insensitive structural equality between called
  // computations; valid across fusions because the pass only mutates the
  // enclosing computation.
  absl::flat_hash_map<std::pair<const HloComputation*, const HloComputation*>,
                      bool>
      callees;
};

static const HloInstruction* StripCopies(const HloInstruction* inst) {
  while (inst->opcode() == HloOpcode::kCopy) {
    inst = inst->operand(0);
  }
  return inst;
}

// Returns true if `a` and `b` are the same instruction up to `copy` chains, or
// identical constants.
static bool AreEquivalentOperands(const HloInstruction* a,
                                  const HloInstruction* b) {
  a = StripCopies(a);
  b = StripCopies(b);
  return a == b || (a->IsConstant() && a->Identical(*b));
}

// Returns true if `a` and `b` call the same computation or two structurally
// equal ones (layout-insensitively).
static bool CallEqualComputations(const HloInstruction* a,
                                  const HloInstruction* b,
                                  PairedRootCache* cache) {
  const HloComputation* callee_a = a->to_apply();
  const HloComputation* callee_b = b->to_apply();
  if (callee_a == callee_b) {
    return true;
  }
  if (callee_a->instruction_count() != callee_b->instruction_count()) {
    return false;
  }
  auto key = callee_a < callee_b ? std::pair(callee_a, callee_b)
                                 : std::pair(callee_b, callee_a);
  auto [it, inserted] = cache->callees.emplace(key, false);
  if (inserted) {
    it->second = callee_a->Equal(*callee_b, /*is_layout_sensitive=*/false);
  }
  return it->second;
}

// Limits of one `ArePairedRoots` query. A visit past either limit answers that
// its roots are not paired, which can only leave two permutes separate. The
// visit limit keeps a query from growing exponentially with the depth of an
// unpaired add or multiply tree, where both operand orders are tried.
constexpr int kMaxPairedRootDepth = 16;
constexpr int kMaxPairedRootVisits = 1024;

struct PairedRootBudget {
  int remaining_visits = kMaxPairedRootVisits;
  // Set once the depth or visit limit cut the search short: negative results
  // found from then on may be false negatives.
  bool truncated = false;
};

static bool ArePairedRootsImpl(const HloInstruction* a, const HloInstruction* b,
                               PairedRootCache* cache, PairedRootBudget* budget,
                               int depth);

// Returns true if every operand of `a` is equivalent to or paired with the
// operand of `b` in the same position, and at least one such pair is paired.
// `a` and `b` must have the same number of operands.
static bool ArePairedOperandLists(const HloInstruction* a,
                                  const HloInstruction* b,
                                  PairedRootCache* cache,
                                  PairedRootBudget* budget, int depth) {
  DCHECK_EQ(a->operand_count(), b->operand_count());
  bool any_paired = false;
  for (int64_t k = 0; k < a->operand_count(); ++k) {
    if (AreEquivalentOperands(a->operand(k), b->operand(k))) {
      continue;
    }
    if (!ArePairedRootsImpl(a->operand(k), b->operand(k), cache, budget,
                            depth + 1)) {
      return false;
    }
    any_paired = true;
  }
  return any_paired;
}

static bool IsConstantOrBroadcastOfConstant(const HloInstruction* inst) {
  inst = StripCopies(inst);
  if (inst == nullptr) {
    return false;
  }
  if (inst->opcode() == HloOpcode::kBroadcast) {
    inst = StripCopies(inst->operand(0));
  }
  return inst != nullptr && inst->opcode() == HloOpcode::kConstant;
}

// If `inst` is a select whose true or false branch is a constant (or broadcast
// of a constant), returns the other branch; otherwise returns nullptr.
static const HloInstruction* NonConstantSelectBranch(
    const HloInstruction* inst) {
  inst = StripCopies(inst);
  if (inst == nullptr || inst->opcode() != HloOpcode::kSelect) {
    return nullptr;
  }
  bool c1 = IsConstantOrBroadcastOfConstant(inst->operand(1));
  bool c2 = IsConstantOrBroadcastOfConstant(inst->operand(2));
  if (c1 == c2) {
    return nullptr;
  }
  return c1 ? inst->operand(2) : inst->operand(1);
}

// Returns true if `a` and `b` are paired operands (such as (hi, lo) pairs from
// 64-bit decomposition via X64SplitLow/X64SplitHigh or TwoSum, adjacent tuple
// elements, or identical operations over paired inputs).
static bool ArePairedRootsImpl(const HloInstruction* a, const HloInstruction* b,
                               PairedRootCache* cache, PairedRootBudget* budget,
                               int depth) {
  if (a == b || a == nullptr || b == nullptr || !a->shape().IsArray() ||
      !b->shape().IsArray() || !ShapeUtil::Compatible(a->shape(), b->shape())) {
    return false;
  }
  auto key = a < b ? std::pair(a, b) : std::pair(b, a);
  if (auto it = cache->instructions.find(key);
      it != cache->instructions.end()) {
    return it->second;
  }
  if (depth > kMaxPairedRootDepth || budget->remaining_visits <= 0) {
    budget->truncated = true;
    return false;
  }
  --budget->remaining_visits;
  bool res = false;
  if (IsTwoSumPair(/*hi=*/a, /*lo=*/b) || IsTwoSumPair(/*hi=*/b, /*lo=*/a) ||
      IsPairedHalfSlice(a, b)) {
    res = true;
  } else if (a->opcode() == HloOpcode::kCustomCall &&
             b->opcode() == HloOpcode::kCustomCall && a->operand_count() == 1 &&
             b->operand_count() == 1 && a->operand(0) == b->operand(0)) {
    absl::string_view ta = a->custom_call_target();
    absl::string_view tb = b->custom_call_target();
    res = (ta == "X64SplitLow" && tb == "X64SplitHigh") ||
          (ta == "X64SplitHigh" && tb == "X64SplitLow") ||
          (ta == "X128SplitLow" && tb == "X128SplitHigh") ||
          (ta == "X128SplitHigh" && tb == "X128SplitLow");
  } else if (a->opcode() == HloOpcode::kGetTupleElement &&
             b->opcode() == HloOpcode::kGetTupleElement &&
             a->operand(0) == b->operand(0)) {
    res = std::abs(a->tuple_index() - b->tuple_index()) == 1;
  } else if (a->opcode() == HloOpcode::kSelect &&
             b->opcode() == HloOpcode::kSelect &&
             AreEquivalentOperands(a->operand(0), b->operand(0))) {
    res = ArePairedRootsImpl(a->operand(1), b->operand(1), cache, budget,
                             depth + 1) ||
          ArePairedRootsImpl(a->operand(2), b->operand(2), cache, budget,
                             depth + 1);
  } else if (a->opcode() == HloOpcode::kCollectivePermute &&
             b->opcode() == HloOpcode::kCollectivePermute &&
             a->operand_count() == 1 && b->operand_count() == 1) {
    auto pa = a->source_target_pairs();
    auto pb = b->source_target_pairs();
    absl::c_sort(pa);
    absl::c_sort(pb);
    res = pa == pb && ArePairedRootsImpl(a->operand(0), b->operand(0), cache,
                                         budget, depth + 1);
  } else if (a->opcode() == HloOpcode::kCall &&
             b->opcode() == HloOpcode::kCall &&
             a->operand_count() == b->operand_count()) {
    // Unlike elementwise binary arithmetic below, calls require non-paired
    // operands (such as index or mask arguments) to match so calls to a shared
    // helper with different parameters are not paired.
    res = CallEqualComputations(a, b, cache) &&
          ArePairedOperandLists(a, b, cache, budget, depth);
  } else if (a->SameOp(*b) && a->operand_count() == b->operand_count()) {
    switch (a->opcode()) {
      case HloOpcode::kCopy:
      case HloOpcode::kNegate:
      case HloOpcode::kAbs:
      case HloOpcode::kReshape:
      case HloOpcode::kBitcast:
      case HloOpcode::kTranspose:
      case HloOpcode::kSlice:
        res = ArePairedRootsImpl(a->operand(0), b->operand(0), cache, budget,
                                 depth + 1);
        break;
      case HloOpcode::kAdd:
      case HloOpcode::kMultiply:
        res = ArePairedRootsImpl(a->operand(0), b->operand(0), cache, budget,
                                 depth + 1) ||
              ArePairedRootsImpl(a->operand(1), b->operand(1), cache, budget,
                                 depth + 1) ||
              ArePairedRootsImpl(a->operand(0), b->operand(1), cache, budget,
                                 depth + 1) ||
              ArePairedRootsImpl(a->operand(1), b->operand(0), cache, budget,
                                 depth + 1);
        break;
      case HloOpcode::kSubtract:
      case HloOpcode::kDivide:
        // Match when either operand pair is paired, allowing paired state
        // fields updated by distinct per-field expressions (as in select and
        // dynamic-update-slice).
        res = ArePairedRootsImpl(a->operand(0), b->operand(0), cache, budget,
                                 depth + 1) ||
              ArePairedRootsImpl(a->operand(1), b->operand(1), cache, budget,
                                 depth + 1);
        break;
      case HloOpcode::kPad:
        res = AreEquivalentOperands(a->operand(1), b->operand(1)) &&
              ArePairedRootsImpl(a->operand(0), b->operand(0), cache, budget,
                                 depth + 1);
        break;
      case HloOpcode::kDynamicSlice: {
        bool same_indices = true;
        for (int64_t k = 1; k < a->operand_count(); ++k) {
          if (!AreEquivalentOperands(a->operand(k), b->operand(k))) {
            same_indices = false;
            break;
          }
        }
        res = same_indices && ArePairedRootsImpl(a->operand(0), b->operand(0),
                                                 cache, budget, depth + 1);
        break;
      }
      case HloOpcode::kDynamicUpdateSlice: {
        bool same_indices = true;
        for (int64_t k = 2; k < a->operand_count(); ++k) {
          if (!AreEquivalentOperands(a->operand(k), b->operand(k))) {
            same_indices = false;
            break;
          }
        }
        res = same_indices && (ArePairedRootsImpl(a->operand(0), b->operand(0),
                                                  cache, budget, depth + 1) ||
                               ArePairedRootsImpl(a->operand(1), b->operand(1),
                                                  cache, budget, depth + 1));
        break;
      }
      case HloOpcode::kConcatenate:
        res = ArePairedOperandLists(a, b, cache, budget, depth);
        break;
      default:
        break;
    }
  }
  if (!res) {
    if (const HloInstruction* branch = NonConstantSelectBranch(a)) {
      res = ArePairedRootsImpl(branch, b, cache, budget, depth + 1);
    }
  }
  if (!res) {
    if (const HloInstruction* branch = NonConstantSelectBranch(b)) {
      res = ArePairedRootsImpl(a, branch, cache, budget, depth + 1);
    }
  }
  if (res || !budget->truncated) {
    cache->instructions[key] = res;
  }
  return res;
}

static bool ArePairedRoots(const HloInstruction* a, const HloInstruction* b,
                           PairedRootCache* cache) {
  PairedRootBudget budget;
  return ArePairedRootsImpl(a, b, cache, &budget, /*depth=*/0);
}

absl::StatusOr<bool> CollectivePermuteCSE::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;

  const bool enable_enzyme_comms_opt =
      module->config().debug_options().xla_enable_enzyme_comms_opt();

  for (HloComputation* computation : module->computations(execution_threads)) {
    if (computation->IsFusionComputation()) {
      continue;
    }

    std::unique_ptr<HloReachabilityMap> reachability;

    std::vector<HloInstruction*> permutes;
    for (HloInstruction* inst : computation->MakeInstructionPostOrder()) {
      if (inst->opcode() == HloOpcode::kCollectivePermute) {
        permutes.push_back(inst);
      }
    }

    if (permutes.size() < 2) {
      continue;
    }

    for (size_t i = 0; i < permutes.size(); ++i) {
      HloInstruction* a = permutes[i];
      if (!a || a->user_count() == 0) {
        continue;
      }
      auto a_pairs = a->source_target_pairs();
      absl::c_sort(a_pairs);
      for (size_t j = i + 1; j < permutes.size(); ++j) {
        HloInstruction* b = permutes[j];
        if (!b || b->user_count() == 0) {
          continue;
        }

        auto b_pairs = b->source_target_pairs();
        absl::c_sort(b_pairs);

        // With a channel id the pairs name partitions, without one they name
        // replicas: such permutes do not move the same data.
        if (a->channel_id().has_value() != b->channel_id().has_value()) {
          continue;
        }
        // Permutes with the same pairs can stand in for each other. When
        // xla_enable_enzyme_comms_opt is enabled, a plain static permute can
        // also stand in for one with a non-empty subset of its pairs, once its
        // result is zeroed on the participants that the latter does not
        // target.
        const bool same_pairs = a_pairs == b_pairs;
        if (!same_pairs && !enable_enzyme_comms_opt) {
          continue;
        }
        const bool can_mask = !same_pairs && IsPlainPermute(a) &&
                              IsPlainPermute(b) && !a->shape().is_dynamic() &&
                              !b->shape().is_dynamic();
        const bool can_a_subsume_b =
            same_pairs ||
            (can_mask && !b_pairs.empty() && a_pairs.size() > b_pairs.size() &&
             HasValidMaskTargets(b_pairs) &&
             absl::c_includes(a_pairs, b_pairs));
        const bool can_b_subsume_a =
            same_pairs ||
            (can_mask && !a_pairs.empty() && b_pairs.size() > a_pairs.size() &&
             HasValidMaskTargets(a_pairs) &&
             absl::c_includes(b_pairs, a_pairs));
        if (!can_a_subsume_b && !can_b_subsume_a) {
          continue;
        }

        HloInstruction* large = a;
        HloInstruction* small = b;
        HloInstruction* replacement =
            can_a_subsume_b
                ? ReuseLargerPermute(computation, a, b, enable_enzyme_comms_opt,
                                     &reachability)
                : nullptr;
        if (replacement == nullptr && can_b_subsume_a) {
          large = b;
          small = a;
          replacement = ReuseLargerPermute(
              computation, b, a, enable_enzyme_comms_opt, &reachability);
        }

        // Two equal-pair windows of one array that differ in one dimension with
        // touching or overlapping intervals are sent by one permute of their
        // union, which moves no element that neither of them moved. Windows
        // behind concatenates are not united: the union would add a user to an
        // operand of a concatenate and extend its live range.
        if (replacement == nullptr && same_pairs && IsPlainPermute(a) &&
            IsPlainPermute(b)) {
          PermuteWindow wa = ResolveWindow(a->mutable_operand(0));
          PermuteWindow wb = ResolveWindow(b->mutable_operand(0));
          if (wa.root == wb.root && wa.root->shape().IsArray()) {
            if (std::optional<int64_t> dim = UnionDim(wa, wb)) {
              PermuteWindow wu = wa;
              wu.starts[*dim] = std::min(wa.starts[*dim], wb.starts[*dim]);
              wu.limits[*dim] = std::max(wa.limits[*dim], wb.limits[*dim]);
              HloInstruction* union_operand = wu.root;
              Shape union_shape = WindowShape(wu);
              if (!wu.IsWholeRoot()) {
                union_operand =
                    SliceOfWindow(computation, wu.root, ResolveWindow(wu.root),
                                  wu, union_shape);
              }
              HloInstruction* union_permute = computation->AddInstruction(
                  a->CloneWithNewOperands(union_shape, {union_operand}));
              union_permute->set_metadata(a->metadata());
              if (!reachability) {
                reachability = HloReachabilityMap::Build(computation);
              }
              for (HloInstruction* old : {a, b}) {
                for (HloInstruction* pred : old->control_predecessors()) {
                  // A predecessor that itself depends on a or b would form a
                  // cycle through the slices that replace them.
                  if (pred != a && pred != b &&
                      !reachability->IsReachable(a, pred) &&
                      !reachability->IsReachable(b, pred)) {
                    ABSL_RETURN_IF_ERROR(
                        pred->AddControlDependencyTo(union_permute));
                  }
                }
                for (HloInstruction* succ : old->control_successors()) {
                  if (succ != a && succ != b) {
                    ABSL_RETURN_IF_ERROR(
                        union_permute->AddControlDependencyTo(succ));
                  }
                }
              }
              for (auto [old, window] : {std::pair(a, wa), std::pair(b, wb)}) {
                // A unit-stride slice of the old permute (such as the slices
                // an earlier union left) becomes a slice of the union directly.
                for (HloInstruction* user : std::vector<HloInstruction*>(
                         old->users().begin(), old->users().end())) {
                  if (user->opcode() != HloOpcode::kSlice ||
                      !absl::c_all_of(user->slice_strides(),
                                      [](int64_t s) { return s == 1; }) ||
                      !user->control_predecessors().empty() ||
                      !user->control_successors().empty()) {
                    continue;
                  }
                  PermuteWindow sub = window;
                  for (int64_t i = 0; i < sub.rank(); ++i) {
                    sub.starts[i] = window.starts[i] + user->slice_starts()[i];
                    sub.limits[i] = window.starts[i] + user->slice_limits()[i];
                  }
                  HloInstruction* replacement = SliceOfWindow(
                      computation, union_permute, wu, sub, user->shape());
                  ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(replacement));
                  ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(user));
                }
                HloInstruction* old_operand = old->mutable_operand(0);
                ABSL_RETURN_IF_ERROR(old->DropAllControlDeps());
                if (old->user_count() != 0) {
                  HloInstruction* replacement = SliceOfWindow(
                      computation, union_permute, wu, window, old->shape());
                  ABSL_RETURN_IF_ERROR(old->ReplaceAllUsesWith(replacement));
                }
                ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(old));
                if (old_operand->opcode() == HloOpcode::kSlice &&
                    old_operand->user_count() == 0 &&
                    old_operand->control_predecessors().empty() &&
                    old_operand->control_successors().empty()) {
                  ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(old_operand));
                }
              }
              // The union takes a's slot and may absorb further permutes;
              // the map no longer describes the computation.
              reachability.reset();
              permutes[i] = a = union_permute;
              permutes[j] = nullptr;
              changed = true;
              continue;
            }
          }
        }

        if (replacement != nullptr) {
          if (!large->control_predecessors().empty()) {
            if (!reachability) {
              reachability = HloReachabilityMap::Build(computation);
            }
            ABSL_RETURN_IF_ERROR(
                RemoveControlDependencies(small, large, reachability.get()));
          }

          if (!same_pairs) {
            replacement =
                MaskSubsetPermuteTargets(computation, replacement, small);
          }

          // Force large to dominate small's location. By default, creating a
          // slice of large and replacing it means slice executes after large
          // and replaces small. Is it possible small was before large? Yes. If
          // small was before large, slice(large) will be computed where large
          // is, replacing the outputs that used small. We might affect memory
          // size if large is delayed. Replacement handles dependencies.
          ABSL_RETURN_IF_ERROR(small->ReplaceAllUsesWith(replacement));
          // Rewriting `small` to `replacement` changes reachability of both
          // `large` and `small`'s users; Replace() only remaps one index.
          reachability.reset();
          if (small->user_count() == 0) {
            ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(small));
          }
          if (small == a) {
            permutes[i] = nullptr;
          }
          if (small == b) {
            permutes[j] = nullptr;
          }
          changed = true;
          if (small == a) {
            break;
          }
        }
      }
    }

    if (enable_enzyme_comms_opt) {
      PairedRootCache paired_root_cache;
      for (size_t i = 0; i < permutes.size(); ++i) {
        HloInstruction* a = permutes[i];
        if (!a || a->user_count() == 0 || !IsPlainPermute(a) ||
            a->shape().dimensions().empty()) {
          continue;
        }
        auto a_pairs = a->source_target_pairs();
        absl::c_sort(a_pairs);
        PermuteWindow wa = ResolveWindow(a->mutable_operand(0));
        if (!wa.root->shape().IsArray()) {
          continue;
        }
        for (size_t j = i + 1; j < permutes.size(); ++j) {
          HloInstruction* b = permutes[j];
          if (!b || b->user_count() == 0 || !IsPlainPermute(b) ||
              !ShapeUtil::Compatible(a->shape(), b->shape())) {
            continue;
          }
          auto b_pairs = b->source_target_pairs();
          absl::c_sort(b_pairs);
          if (a_pairs != b_pairs ||
              a->channel_id().has_value() != b->channel_id().has_value()) {
            continue;
          }
          PermuteWindow wb = ResolveWindow(b->mutable_operand(0));
          if (wa.root == wb.root || !wb.root->shape().IsArray() ||
              wa.starts != wb.starts || wa.limits != wb.limits ||
              !ArePairedRoots(wa.root, wb.root, &paired_root_cache)) {
            continue;
          }
          if (!reachability) {
            reachability = HloReachabilityMap::Build(computation);
          }
          if (reachability->IsReachable(a, b) ||
              reachability->IsReachable(b, a)) {
            continue;
          }

          int64_t d0 = a->shape().dimensions(0);
          Shape concat_shape = a->shape();
          concat_shape.set_dimensions(0, 2 * d0);
          HloInstruction* concat =
              computation->AddInstruction(HloInstruction::CreateConcatenate(
                  concat_shape, {a->mutable_operand(0), b->mutable_operand(0)},
                  /*dimension=*/0));
          HloInstruction* fused_permute = computation->AddInstruction(
              a->CloneWithNewOperands(concat_shape, {concat}));
          fused_permute->set_metadata(a->metadata());
          for (HloInstruction* old : {a, b}) {
            for (HloInstruction* pred : old->control_predecessors()) {
              if (pred != a && pred != b &&
                  !reachability->IsReachable(a, pred) &&
                  !reachability->IsReachable(b, pred)) {
                ABSL_RETURN_IF_ERROR(pred->AddControlDependencyTo(fused_permute));
              }
            }
            for (HloInstruction* succ : old->control_successors()) {
              if (succ != a && succ != b) {
                ABSL_RETURN_IF_ERROR(fused_permute->AddControlDependencyTo(succ));
              }
            }
          }
          for (auto [old, offset0] :
               {std::pair(a, int64_t{0}), std::pair(b, d0)}) {
            for (HloInstruction* user : std::vector<HloInstruction*>(
                     old->users().begin(), old->users().end())) {
              if (user->opcode() != HloOpcode::kSlice ||
                  !absl::c_all_of(user->slice_strides(),
                                  [](int64_t s) { return s == 1; }) ||
                  !user->control_predecessors().empty() ||
                  !user->control_successors().empty()) {
                continue;
              }
              std::vector<int64_t> starts(user->slice_starts().begin(),
                                          user->slice_starts().end());
              std::vector<int64_t> limits(user->slice_limits().begin(),
                                          user->slice_limits().end());
              std::vector<int64_t> strides(starts.size(), 1);
              starts[0] += offset0;
              limits[0] += offset0;
              HloInstruction* replacement =
                  computation->AddInstruction(HloInstruction::CreateSlice(
                      user->shape(), fused_permute, starts, limits, strides));
              ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(replacement));
              ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(user));
            }
            ABSL_RETURN_IF_ERROR(old->DropAllControlDeps());
            if (old->user_count() != 0) {
              std::vector<int64_t> starts(old->shape().dimensions().size(), 0);
              std::vector<int64_t> limits(old->shape().dimensions().begin(),
                                          old->shape().dimensions().end());
              std::vector<int64_t> strides(starts.size(), 1);
              starts[0] = offset0;
              limits[0] = offset0 + d0;
              HloInstruction* replacement =
                  computation->AddInstruction(HloInstruction::CreateSlice(
                      old->shape(), fused_permute, starts, limits, strides));
              ABSL_RETURN_IF_ERROR(old->ReplaceAllUsesWith(replacement));
            }
            ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(old));
          }
          reachability.reset();
          paired_root_cache.instructions.clear();
          permutes[i] = nullptr;
          permutes[j] = nullptr;
          changed = true;
          break;
        }
      }
    }
  }
  return changed;
}

namespace {

const HloPassFactory* const kCollectivePermuteCSERegistration =
    RegisterHloPassFactory<DefaultHloPassFactory<CollectivePermuteCSE>>(
        "collective-permute-cse");

}  // namespace

}  // namespace xla
