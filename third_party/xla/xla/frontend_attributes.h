#ifndef XLA_FRONTEND_ATTRIBUTES_H_
#define XLA_FRONTEND_ATTRIBUTES_H_
/* Copyright 2017 The OpenXLA Authors.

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
#include <cstdint>
#include <optional>

#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"

namespace xla {
namespace frontend {

// Attribute which indicates that an in-place instruction has disjoint read
// and write regions w.r.t aliased input/output buffers.
inline constexpr char kXlaDisjointReadWriteRegions[] =
    "xla_disjoint_read_write_regions";

// Set frontend attribute on 'instruction' which indices that in-place
// 'instruction' has disjoint read/write buffer regions.
void SetDisjointReadWriteRegionsAttr(HloInstruction* instruction);

// Erases all spellings of the disjoint read/write regions frontend attribute
// from 'instruction'.
void EraseDisjointReadWriteRegionsAttr(HloInstruction* instruction);

// Returns 'true' if in-place 'instruction' has the kXlaDisjointReadWriteRegions
// frontend attribute set (returns false otherwise).
bool HasDisjointReadWriteRegionsAttr(const HloInstruction* instruction);

// Indicates that an operation issues PDL launch.
inline constexpr absl::string_view kXlaPdlLaunch = "xla.pdl_launch";

// Indicates that an operation issues PDL launch.
bool DoesPdlLaunch(const HloInstruction&);

// Frontend attribute name for operands that should not be assumed invariant.
// The attribute value is a comma-separated list of operand indices.
inline constexpr absl::string_view kXlaNoInvariantOperands =
    "xla.no_invariant_operands";

// Returns a set of operand indices that should not be assumed invariant.
absl::flat_hash_set<int> NonInvariantOperands(const HloInstruction&);

// Frontend attribute name for instruction latency in nanoseconds.
inline constexpr absl::string_view kXlaLatencyMetadata = "latency_metadata";

std::optional<int64_t> GetLatencyMetadataNs(const HloInstruction& instruction);

// Frontend attribute name for LatencyHidingScheduler hints (e.g.,
// "force_early", "force_delay", "force_delay_async").
inline constexpr absl::string_view kXlaSchedulerHint = "scheduler_hint";

// Frontend attribute name for tie-breaking priority among force-delayed
// instructions in LatencyHidingScheduler.
inline constexpr absl::string_view kXlaSchedulerDelayPriority =
    "scheduler_delay_priority";

// Frontend attribute name for collective cost metadata.
inline constexpr absl::string_view kXlaCollectiveCostMetadata =
    "collective_cost_metadata";

// Attribute which indicates that copy insertion should avoid inserting copies
// for while loops. Can be set as a frontend attribute on kWhile instructions
// or via xla_backend_extra_options in DebugOptions.
inline constexpr char kXlaDisableWhileLoopCopies[] =
    "xla_disable_while_loop_copies";

// Returns 'true' if while loop copies should be disabled for 'instruction'.
bool HasDisableWhileLoopCopiesAttr(const HloInstruction* instruction);

// Attribute which indicates that dead code elimination / tuple pruning should
// avoid modifying while loops. Can be set as a frontend attribute on kWhile
// instructions or via xla_backend_extra_options in DebugOptions.
inline constexpr char kXlaDisableWhileLoopDce[] = "xla_disable_while_loop_dce";
inline constexpr char kXlaPreserveTupleIndices[] = "xla_preserve_tuple_indices";

// Returns 'true' if while loop DCE / tuple pruning should be disabled for
// 'instruction'.
bool HasDisableWhileLoopDceAttr(const HloInstruction* instruction);

}  // namespace frontend
}  // namespace xla

#endif  // XLA_FRONTEND_ATTRIBUTES_H_
