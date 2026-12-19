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

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/pjrt/tiled_linearizer.h"
#include "xla/pjrt/transpose.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace {

absl::NoDestructor<ThreadSafeTransposePlanCache> chunked_plan_cache(1024);

}  // namespace

/*static*/ std::shared_ptr<TransposePlan>
TiledLinearizer::CreateChunkedTransposePlan(
    bool is_h2d, const Shape& host_shape,
    std::optional<absl::Span<int64_t const>> host_byte_strides,
    const Shape& device_shape, int64_t target_chunk_bytes,
    int64_t offset_alignment, int64_t size_alignment,
    bool split_wide_elements_into_32bit_planes) {
  if (target_chunk_bytes <= 0 || !device_shape.IsArray() ||
      !device_shape.has_layout() || !host_shape.IsArray() ||
      !host_shape.is_static() ||
      host_shape.element_type() != device_shape.element_type() ||
      host_shape.dimensions() != device_shape.dimensions()) {
    return nullptr;
  }
  const Layout& device_layout = device_shape.layout();
  if (!device_layout.split_configs().empty() ||
      device_layout.has_physical_shape()) {
    return nullptr;
  }
  absl::Span<int64_t const> dims = device_shape.dimensions();
  absl::Span<int64_t const> minor_to_major = device_layout.minor_to_major();
  if (dims.empty() || minor_to_major.size() != dims.size()) {
    return nullptr;
  }
  offset_alignment = std::max<int64_t>(1, offset_alignment);
  size_alignment = std::max(offset_alignment, size_alignment);
  // On H2D, `prefix_bytes` is prepended to chunk 0's first-plane DMA and shifts
  // all subsequent chunk/plane offsets.
  const int64_t prefix_bytes =
      device_layout.dynamic_shape_metadata_prefix_bytes();
  CHECK_GE(prefix_bytes, 0);
  if (is_h2d && (prefix_bytes % offset_alignment != 0 ||
                 prefix_bytes % size_alignment != 0)) {
    return nullptr;
  }
  const int64_t total_device_bytes = ShapeUtil::ArraySize(device_shape);
  if (total_device_bytes <= target_chunk_bytes) {
    return nullptr;
  }
  const int64_t elem_bits = ShapeUtil::ElementSizeInBits(device_shape);
  const int64_t host_bits =
      primitive_util::ByteWidth(device_shape.element_type()) * 8;
  // Rejects:
  // - On-device element bit widths that match neither the primitive storage
  //   width nor the unpacked host byte width (e.g., `E(16)` or `E(32)` padding
  //   on 8/16-bit types).
  // - Non-power-of-two bit widths or widths above 128 bits.
  const PrimitiveType element_type = device_shape.element_type();
  if (elem_bits <= 0 || elem_bits > 128 || 128 % elem_bits != 0 ||
      (elem_bits != primitive_util::StorageBitWidth(element_type) &&
       elem_bits != host_bits)) {
    return nullptr;
  }
  const bool has_planes =
      split_wide_elements_into_32bit_planes && elem_bits > 32;
  const int num_planes = has_planes ? static_cast<int>(elem_bits / 32) : 1;
  const int64_t elem_byte_width =
      has_planes ? 4 : std::max<int64_t>(1, elem_bits / 8);
  const int bits_per_pack = static_cast<int>(std::min<int64_t>(elem_bits, 32));
  const int ndim = static_cast<int>(dims.size());
  absl::InlinedVector<int64_t, 6> tiling_storage;
  std::vector<TransposePlan::Tiling> device_tilings;
  if (!TiledLinearizer::ResolveDeviceTilings(
           dims, ndim + (has_planes ? 1 : 0), elem_byte_width, device_layout,
           bits_per_pack, /*keep_single_1d_tile=*/true, tiling_storage,
           device_tilings)
           .ok()) {
    return nullptr;
  }

  constexpr int64_t kMaxChunks = 1024;
  TransposePlan::Options options;
  options.elem_size_in_bytes = elem_byte_width;
  options.chunk_leading_dim_as_planes = has_planes;
  if (has_planes && (element_type == F64 || element_type == C128)) {
    options.transformation = is_h2d ? TransposePlan::Transformation::kF64ToEf57
                                    : TransposePlan::Transformation::kEf57ToF64;
  }
  options.num_threads = static_cast<int>(
      std::min(kMaxChunks,
               CeilOfRatio<int64_t>(total_device_bytes, target_chunk_bytes)));
  absl::InlinedVector<int64_t, 4> plan_dims;
  absl::InlinedVector<int64_t, 4> permutation;
  absl::InlinedVector<int64_t, 4> input_strides;
  auto has_unpacked_host_layout = [&](const Shape& s) {
    if (!s.has_layout()) {
      return false;
    }
    const Layout& l = s.layout();
    return l.minor_to_major().size() == dims.size() && l.tiles().empty() &&
           l.element_size_in_bits() == 0 &&
           l.tail_padding_alignment_in_elements() == 1 &&
           l.split_configs().empty() &&
           l.dynamic_shape_metadata_prefix_bytes() == 0 &&
           !l.has_physical_shape();
  };

  if (is_h2d) {
    input_strides.resize(dims.size());
    if (host_byte_strides && !host_byte_strides->empty()) {
      if (host_byte_strides->size() != dims.size()) {
        return nullptr;
      }
      absl::c_copy(*host_byte_strides, input_strides.begin());
    } else if (!has_unpacked_host_layout(host_shape) ||
               !ShapeUtil::UnpackedByteStrides(host_shape,
                                               absl::MakeSpan(input_strides))
                    .ok()) {
      return nullptr;
    }
    plan_dims.assign(dims.begin(), dims.end());
    if (has_planes) {
      input_strides.push_back(4);
      plan_dims.push_back(num_planes);
      permutation.push_back(ndim);
    }
    permutation.insert(permutation.end(), minor_to_major.rbegin(),
                       minor_to_major.rend());
    options.input_striding = TransposePlan::Striding{input_strides};
    options.output_tiling = std::move(device_tilings);
    if (elem_bits < 8) {
      options.dest_bits_per_element = static_cast<int>(elem_bits);
    }
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kOutput;
    options.tile_padding = uint8_t{0};
  } else {
    DCHECK(!host_byte_strides.has_value());
    if (!has_unpacked_host_layout(host_shape)) {
      return nullptr;
    }
    if (has_planes) {
      plan_dims.push_back(num_planes);
    }
    absl::InlinedVector<int64_t, 4> logical_to_phys(dims.size());
    for (auto it = minor_to_major.rbegin(); it != minor_to_major.rend(); ++it) {
      logical_to_phys[*it] = plan_dims.size();
      plan_dims.push_back(dims[*it]);
    }
    absl::Span<int64_t const> host_m2m = host_shape.layout().minor_to_major();
    for (auto it = host_m2m.rbegin(); it != host_m2m.rend(); ++it) {
      permutation.push_back(logical_to_phys[*it]);
    }
    if (has_planes) {
      permutation.push_back(0);
    }
    options.input_tiling = std::move(device_tilings);
    if (elem_bits < 8) {
      options.src_bits_per_element = static_cast<int>(elem_bits);
    }
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kInput;
  }
  options.dims = plan_dims;
  options.permutation = permutation;

  absl::StatusOr<std::shared_ptr<TransposePlan>> cached =
      chunked_plan_cache->GetOrCreate(options);
  if (!cached.ok() || (*cached)->Parallelism() <= 1) {
    return nullptr;
  }
  std::shared_ptr<TransposePlan> plan = *std::move(cached);
  if (offset_alignment > 1 || size_alignment > 1) {
    for (int i = 0; i < plan->Parallelism(); ++i) {
      const int64_t offset = is_h2d ? plan->OutputChunkOffsetBytes(i)
                                    : plan->InputChunkOffsetBytes(i);
      const int64_t size =
          is_h2d ? plan->OutputChunkSizeBytes(i) : plan->InputChunkSizeBytes(i);
      if (offset % offset_alignment != 0 || size % size_alignment != 0) {
        return nullptr;
      }
    }
  }
  const int last_chunk = plan->Parallelism() - 1;
  const int64_t tiled_bytes =
      plan->NumChunkPlanes() *
      ((is_h2d ? plan->OutputChunkOffsetBytes(last_chunk)
               : plan->InputChunkOffsetBytes(last_chunk)) +
       (is_h2d ? plan->OutputChunkSizeBytes(last_chunk)
               : plan->InputChunkSizeBytes(last_chunk)));
  const int64_t tail_pad_bytes = total_device_bytes - tiled_bytes;
  CHECK_GE(tail_pad_bytes, 0);
  // Multi-plane layouts pack planes back-to-back without inter-plane padding,
  // and on H2D `tail_pad_bytes` is appended to the last chunk's DMA.
  if (tail_pad_bytes > 0 &&
      (has_planes || (is_h2d && tail_pad_bytes % size_alignment != 0))) {
    return nullptr;
  }
  return plan;
}

}  // namespace xla
