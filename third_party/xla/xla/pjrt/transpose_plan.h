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

#ifndef XLA_PJRT_TRANSPOSE_PLAN_H_
#define XLA_PJRT_TRANSPOSE_PLAN_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/pjrt/transpose_kernels.h"

namespace xla {
namespace transpose_internal {

enum class Transformation {
  kNone = 0,
  kF64ToEf57 = 1,
  kEf57ToF64 = 2,
  // Internal-only transformations inferred from `dest_bits_per_element` /
  // `src_bits_per_element` (not part of the public
  // `TransposePlan::Transformation` enum).
  kPackSubbyte = 3,
  kUnpackSubbyte = 4,
};

enum class ChunkContiguity {
  kNone,
  kInput,
  kOutput,
};

// Valid and allocated element counts for one loop group.
//
// An independent (evenly-divided) loop gets its own single-loop group with
// `valid == alloc == extent` and `unit_size = 1`. Multiple loops share a group
// when their bounds depend on each other: a tiled dimension with a remainder
// (`dim_size % t0 != 0`) or a `CacheBlockLoops` split.
//
// Invariant: `0 <= valid <= alloc`. Indices in `[0, valid)` are logical data
// elements; indices in `[valid, alloc)` are trailing layout-tile padding slots
// allocated on the tiled side.
struct GroupBounds {
  int64_t valid = 0;
  int64_t alloc = 0;

  bool is_partial() const { return valid < alloc; }
  bool operator==(const GroupBounds& other) const = default;
};

// Represents one loop level in the planner's loop nest.
//
// Loops that decompose the same dimension share a `group_id` indexing a
// parallel `std::vector<GroupBounds>` and appear in outer-to-inner tiling
// order, with distinct `unit_size`s (usually decreasing, except on layouts
// like 1D `(1024)(128)(4, 1)` where the 128-lane loop with `unit_size = 1`
// sits outside the 4-row packing loop with `unit_size = 128`).
//
// For example, a dimension of size 13 with 2-level tiling `[8, 2]` turns into
// three nested loops sharing `GroupBounds{valid=13, alloc=16}`:
//   - Outer 8-element tiles: `unit_size = 8` (extent `ceil(16 / 8) = 2`).
//   - 2-element sub-tiles inside an 8-element tile: `unit_size = 2`
//     (extent `ceil(8 / 2) = 4`).
//   - Elements inside a 2-element sub-tile: `unit_size = 1`
//     (extent `ceil(2 / 1) = 2`).
// An untiled dimension of size 13 is a single loop with `unit_size = 1` and
// `GroupBounds{valid=13, alloc=13}` (extent `13`).
struct Loop {
  // Opaque index into the parallel `GroupBounds` table grouping nested loops
  // whose bounds depend on each other.
  int group_id = 0;

  // Number of elements along this group covered by a single iteration of this
  // loop (distinct within a group; 1 for single-element steps).
  int64_t unit_size = 1;

  int64_t lda = 0;  // Stride in A for this loop.
  int64_t ldb = 0;  // Stride in B for this loop.

  // True for the leading contiguous plane dimension kept unpartitioned across
  // chunks when `num_chunk_planes > 1`.
  bool is_plane = false;

  // Number of parallel threads to use for this loop.
  int64_t parallelism = -1;

  // Minimum step size (in iterations) when partitioning this loop across chunks
  // (1 unless constrained by cache-line, ef57 pair, sub-byte, or
  // `chunk_alignment_bytes` boundaries).
  int64_t chunk_step = 1;

  // Is this loop which should remain contiguous to ensure the requested
  // chunk contiguity?
  // 0 = not contiguous
  // 1 = boundary loop
  // 2 = deep inner loop
  int contiguity = 0;

  bool operator==(const Loop& other) const = default;
  std::string ToString() const;
};

struct PlanOptions {
  size_t elem_size_in_bytes = 0;
  absl::Span<int64_t const> dims;
  absl::Span<int64_t const> permutation;
  std::vector<absl::Span<int64_t const>> input_tiling;
  std::optional<absl::Span<int64_t const>> input_striding;
  std::vector<absl::Span<int64_t const>> output_tiling;
  Transformation transformation = Transformation::kNone;
  std::optional<int> src_bits_per_element;
  std::optional<int> dest_bits_per_element;
  int num_threads = 1;
  ChunkContiguity chunk_contiguity = ChunkContiguity::kNone;
  bool chunk_leading_dim_as_planes = false;
  int64_t chunk_alignment_bytes = 1;
  std::optional<uint8_t> tile_padding;
};

// Flattened transpose plan returned by `BuildTransposePlan`: contains only the
// flattened per-chunk `TransposeOp` sequences, scratch-buffer sizing, and chunk
// metadata needed for execution.
struct FlattenedPlan {
  // Size of each element in bytes.
  int64_t elem_size_in_bytes = 0;

  // Number of elements in the input array.
  int64_t num_elems = 0;

  // Input and output size, in number of elements. Ignores any input striding,
  // but accounts for tiling.
  int64_t input_num_elems = 0;
  int64_t output_num_elems = 0;

  // Per-chunk byte offsets and sizes into the input and output arrays.
  // `offset_bytes` are the physical offsets of the start of each chunk (minimum
  // byte addresses touched by that chunk) relative to the logical start
  // (index 0) of the array. Note: if the input strides are negative, these
  // offsets can also be negative.
  std::vector<int64_t> input_chunk_offset_bytes;
  std::vector<int64_t> output_chunk_offset_bytes;

  // `iteration_offsets` are the byte offsets of the first logical element of
  // each chunk's iteration space, relative to the physical start of that chunk
  // (i.e. relative to `input_chunk_offset_bytes`). These are non zero for
  // negative strides, where the chunk may start before the logical start of the
  // array.
  std::vector<int64_t> input_chunk_iteration_offsets;
  std::vector<int64_t> output_chunk_iteration_offsets;
  std::vector<int64_t> input_chunk_size_bytes;
  std::vector<int64_t> output_chunk_size_bytes;
  int64_t max_input_chunk_size_bytes = 0;
  int64_t max_output_chunk_size_bytes = 0;

  int num_chunk_planes = 1;
  int64_t chunk_plane_stride_bytes = 0;

  // Flattened preorder plan ops per chunk (indexed by chunk_id).
  absl::InlinedVector<std::vector<TransposeOp>, 1> chunk_ops;

  // Maximum per-chunk scratch buffer size in bytes (64-byte aligned). 0 means
  // no scratch buffer is required.
  int64_t scratch_size = 0;
};

// Exposed for testing.
// Returns the padded trip count `ceil(enclosing_span / loop.unit_size)` where
// `enclosing_span` is the smallest `other.unit_size > loop.unit_size` in the
// same group, or `bounds[loop.group_id].alloc` if `loop` is outermost in its
// group.
int64_t LoopExtent(const Loop& loop, absl::Span<const Loop> loops,
                   absl::Span<const GroupBounds> bounds);
void RemoveTrivialLoops(std::vector<Loop>& loops,
                        absl::Span<const GroupBounds> bounds);
void CoalesceLoops(std::vector<Loop>& loops, std::vector<GroupBounds>& bounds);
void ChooseLoopOrder(std::vector<Loop>& loop_order,
                     absl::Span<const GroupBounds> bounds = {},
                     ChunkContiguity chunk_contiguity = ChunkContiguity::kNone,
                     bool is_identity_permutation = false,
                     int64_t elem_size_in_bytes = 0,
                     int input_elements_per_byte = 1,
                     int output_elements_per_byte = 1);
// Splits loops for L2 (~256 KiB) and L1 (64-byte cache line) locality
// into outer/inner pairs sharing the same `group_id` so `ChooseLoopOrder` can
// order the outer block loops against sibling dimensions. Returns true if any
// loop was split.
bool CacheBlockLoops(std::vector<Loop>& loops,
                     absl::Span<const GroupBounds> bounds,
                     int64_t elem_size_in_bytes,
                     int input_elements_per_byte = 1,
                     int output_elements_per_byte = 1);

// Builds a flattened transpose plan from `options`.
absl::StatusOr<FlattenedPlan> BuildTransposePlan(const PlanOptions& options);

}  // namespace transpose_internal
}  // namespace xla

#endif  // XLA_PJRT_TRANSPOSE_PLAN_H_
