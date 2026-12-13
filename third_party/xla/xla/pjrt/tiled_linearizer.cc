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

#include "xla/pjrt/tiled_linearizer.h"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/attributes.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "third_party/gloop/util/gtl/c_memcpy.h"
#include "third_party/gloop/util/gtl/c_memset.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/pjrt/tiled_linearizer_highway.h"
#include "xla/pjrt/transpose.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/tsl/util/safe_reinterpret_cast.h"
#include "xla/types.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"

namespace xla {
namespace {

bool HasLinearLayout(const Layout& layout) {
  return !layout.tiles().empty() &&
         layout.tiles()[0].dimensions() == absl::Span<const int64_t>({1});
}

constexpr PrimitiveType X64ComponentType(const PrimitiveType x64_type) {
  if (!primitive_util::IsArrayType(x64_type) ||
      primitive_util::BitWidth(x64_type) != 64) {
    return x64_type;
  }
  if (primitive_util::IsComplexType(x64_type)) {
    return primitive_util::ComplexComponentType(x64_type);
  }
  return primitive_util::IsFloatingPointType(x64_type) ? F32 : U32;
}

// All-ones bit-pattern is a quiet NaN for IEEE/OCP float types with NaN
// (F32, F16, BF16, F8E5M2, F8E4M3FN, etc.), so a single repeated byte works
// across packed element widths.
constexpr uint8_t kPadByte = 0xff;

// TensorCore lane count as constexpr used for template specialization.
template <int64_t kTcLaneCount>
using TcLaneCountConstant = std::integral_constant<int64_t, kTcLaneCount>;

template <typename F>
absl::Status TcLaneCountSwitch(F&& f, int64_t lane_count) {
  switch (lane_count) {
    case 128:
      std::invoke(f, TcLaneCountConstant<128>());
      return absl::OkStatus();
    default:
      return absl::UnimplementedError(
          absl::StrCat("unhandled lane_count ", lane_count));
  }
}

// TensorCore lane count as constexpr used for template specialization.
template <int64_t kElementPackingFactor>
using ElementPackingFactorConstant =
    std::integral_constant<int64_t, kElementPackingFactor>;

template <typename F>
auto ElementPackingFactorSwitch(F&& f, const int64_t packing_factor) {
  switch (packing_factor) {
    case 1:
      return std::invoke(f, ElementPackingFactorConstant<1>());
    case 2:
      return std::invoke(f, ElementPackingFactorConstant<2>());
    case 4:
      return std::invoke(f, ElementPackingFactorConstant<4>());
    case 8:
      return std::invoke(f, ElementPackingFactorConstant<8>());
    case 16:
      return std::invoke(f, ElementPackingFactorConstant<16>());
    case 32:
      return std::invoke(f, ElementPackingFactorConstant<32>());
    default:
      LOG(FATAL) << "unhandled packing_factor" << packing_factor;
  }
}

template <typename R, typename F>
R ElementPackingFactorSwitch(F&& f, const int64_t packing_factor) {
  return ElementPackingFactorSwitch(std::forward<F>(f), packing_factor);
}

std::string FormatLinearizedLiteral(const Shape& literal_shape,
                                    absl::Span<const uint32_t> values) {
  return absl::StrJoin(
      values, ", ", [&literal_shape](std::string* out, uint64_t value) {
        auto component_type = X64ComponentType(literal_shape.element_type());
        primitive_util::PrimitiveTypeSwitch<void>(
            [&](auto constant_type) {
              if constexpr (primitive_util::IsArrayType(constant_type) &&
                            primitive_util::BitWidth(constant_type) <= 32) {
                using NativeT = primitive_util::NativeTypeOf<constant_type>;
                using BitsT = UnsignedIntegerTypeForSizeType<sizeof(NativeT)>;
                constexpr auto kBitWidth =
                    primitive_util::BitWidth(constant_type);
                constexpr int kSubElements = 32 / kBitWidth;
                for (int i = 0; i < kSubElements; ++i) {
                  if (i > 0) {
                    absl::StrAppendFormat(out, ", ");
                  }
                  auto bits = static_cast<BitsT>(value);
                  if constexpr (primitive_util::IsFloatingPointType(
                                    constant_type)) {
                    auto native = Eigen::numext::bit_cast<NativeT>(bits);
                    absl::StrAppendFormat(out, "%g",
                                          static_cast<float>(native));
                  } else if constexpr (primitive_util::IsSignedIntegralType(
                                           constant_type)) {
                    auto native = static_cast<NativeT>(value);
                    absl::StrAppendFormat(out, "%d",
                                          static_cast<int32_t>(native));
                  } else {
                    absl::StrAppendFormat(out, "%#x", bits);
                  }
                  value >>= kBitWidth;
                }
              }
            },
            component_type);
      });
}

template <int64_t kPackingFactor>
void RepackFromSparseCoreLayout(absl::Span<const uint32_t> input,
                                absl::Span<uint8_t> output) {
  const size_t output_bytes = output.size();
  if constexpr (kPackingFactor <= 4) {
    gtl::c_memcpy(output, input, output_bytes);
  } else {
    constexpr int kBitsPerElement = 32 / kPackingFactor;
    const size_t num_elements = output_bytes;
    gtl::c_memset_n(output, 0, output_bytes);
    const uint8_t* input_bytes = reinterpret_cast<const uint8_t*>(input.data());
    for (size_t i = 0; i < num_elements; ++i) {
      size_t byte_idx = (i * kBitsPerElement) / CHAR_BIT;
      size_t bit_offset = (i * kBitsPerElement) % CHAR_BIT;
      uint8_t mask = (1 << kBitsPerElement) - 1;
      output[i] = (input_bytes[byte_idx] >> bit_offset) & mask;
    }
  }
}

absl::Span<uint8_t> GetLiteralAsMutableSpan(MutableLiteralBase* literal) {
  return absl::MakeSpan(
      tsl::safe_reinterpret_cast<uint8_t*>(literal->untyped_data()),
      literal->size_bytes());
}

void CreateGarbageFilledLiteral(const Shape& shape,
                                MutableLiteralBase* literal) {
  // Use Compatible instead of Equal because host-offloaded tensors may have
  // layout/tiling differences (such as linear tiled layouts T(1)L(1024))
  // between the device shape and the host literal shape, but their logical
  // shapes (dimensions and element type) are compatible.
  DCHECK(ShapeUtil::Compatible(shape, literal->shape()))
      << "shape: " << shape.ToString(true)
      << ", literal->shape(): " << literal->shape().ToString(true);
  primitive_util::ArrayTypeSwitch(
      [&](auto ptype) {
        using NativeT = primitive_util::NativeTypeOf<ptype>;
        if constexpr (ptype == PRED) {
          literal->PopulateWithValue<bool>(false);
          return;
        }
        if constexpr (primitive_util::IsSignedIntegralType(ptype)) {
          constexpr int64_t kGarbage{0x5a5a5a5a5a5a5a5a};
          literal->PopulateWithValue<NativeT>(static_cast<NativeT>(kGarbage));
          return;
        }
        if constexpr (primitive_util::IsUnsignedIntegralType(ptype)) {
          constexpr uint64_t kGarbage{0xcdcdcdcdcdcdcdcd};
          literal->PopulateWithValue<NativeT>(static_cast<NativeT>(kGarbage));
          return;
        }
        if constexpr (primitive_util::IsFloatingPointType(ptype)) {
          const NativeT kGarbage =
              static_cast<NativeT>(std::numeric_limits<NativeT>::quiet_NaN());
          literal->PopulateWithValue<NativeT>(kGarbage);
          return;
        }
        if constexpr (primitive_util::IsComplexType(ptype)) {
          using ComponentT = typename NativeT::value_type;
          constexpr ComponentT kGarbage =
              std::numeric_limits<ComponentT>::quiet_NaN();
          literal->PopulateWithValue<NativeT>(NativeT{kGarbage, kGarbage});
          return;
        }
        LOG(FATAL) << "unhandled primitive type: "
                   << PrimitiveType_Name(ptype());
      },
      shape.element_type());
}
}  // namespace

namespace {

// Reorders a 4/8/16-bit packed input to the host expected layout. This is the
// reverse transform of RepackToHardwareLayout
//
// Precondition: Input size is a multiple of chunk lanes.
//
// Example of BF16: "|" is the pack operation for two 16 bits number.
//
// Input:  b1  |a1   b2  |a2    ....     b128|a128 (128 elements, 512 bytes)
//         d1  |c1   d2  |c2    ....     d128|c128 (128 elements, 512 bytes)
//
// Output: a1  |a2   a3  |a4    ....     a127|a128 (64 elements, 256 bytes)
//         b1  |b2   b3  |b4    ....     b127|b128 (64 elements, 256 bytes)
//         c1  |c2   c3  |c4    ....     c127|c128 (64 elements, 256 bytes)
//         d1  |d2   d3  |d4    ....     d127|d128 (64 elements, 256 bytes)
//
template <int64_t kPackingFactor, int64_t kLaneCount>
void RepackToHostLayout(absl::Span<const uint32_t> input,
                        absl::Span<uint8_t> output) {
  constexpr int kTpuToCpuExpansionFactor =
      CeilOfRatio<size_t>(kPackingFactor, sizeof(uint32_t));
  constexpr int kExpandedLaneCount = kLaneCount * kTpuToCpuExpansionFactor;
  // We repack a sublane at a time, more than enough to occupy the SIMD lanes on
  // the host. While our input is a multiple of kLaneCount, our output may not
  // be because linearized data is padded to a multiple of the number of lanes.
  // Each lane delinearizes to `kTpuToCpuExpansionFactor` uint32_t values. If
  // our output is smaller, we delinearize into a staging buffer and copy the
  // needed values out.
  // N.B. Expansion occurs when we are delinearizing types which are smaller
  // than a byte because those types take up less space on the TPU (typically
  // the number of bits in the type) than on the CPU (typeically 8 bits).
  uint32_t staging_buffer[kExpandedLaneCount];
  constexpr int kBytesReadPerSublane = kLaneCount * sizeof(uint32_t);
  constexpr int kBytesWrittenPerSublane =
      kBytesReadPerSublane * kTpuToCpuExpansionFactor;
  const size_t output_bytes = output.size();
  const size_t full_writes = output_bytes / kBytesWrittenPerSublane;
  const size_t partial_bytes_remaining = output_bytes % kBytesWrittenPerSublane;
  if constexpr (kPackingFactor > 1) {
    for (size_t i = 0; i < full_writes; ++i) {
      RepackToHostLayoutSublaneHighway<kPackingFactor, kLaneCount>(
          &input[kLaneCount * i], tsl::safe_reinterpret_cast<uint32_t*>(
                                      &output[kBytesWrittenPerSublane * i]));
    }
    if (partial_bytes_remaining > 0) {
      RepackToHostLayoutSublaneHighway<kPackingFactor, kLaneCount>(
          &input[kLaneCount * full_writes], staging_buffer);
      std::memcpy(&output[kBytesWrittenPerSublane * full_writes],
                  staging_buffer, partial_bytes_remaining);
    }
  } else {
    gtl::c_memcpy(output, input, output.size());
  }
}

struct LinearizerCache {
  LinearizerCache() : cache(1024) {}
  absl::Mutex mu;
  TransposePlanCache cache ABSL_GUARDED_BY(mu);
};

LinearizerCache* linearizer_cache = new LinearizerCache;

// Returns true if `tilings` (after appending any implicit `(packing_factor, 1)`
// subtile) uses an element bit width and sub-byte word packing that
// `TransposePlan` supports directly; tile dimensions and divisibility are
// checked by `TransposePlan::Create`.
bool IsValidSubtilePacking(absl::Span<const TransposePlan::Tiling> tilings,
                           int64_t byte_width, int bits_per_pack,
                           int packing_factor) {
  // Permanent TPU/XLA constraint: `element_size_in_bits` must evenly divide a
  // 32-bit word (1, 2, 4, 8, 16, or 32).
  if (bits_per_pack <= 0 || bits_per_pack * packing_factor != 32) {
    return false;
  }
  // Native byte-aligned widths (`bf16`/`f16`/`s8`/`u8`/`f8`/`pred`) work with
  // any valid subtile; widened-in-slot layouts (e.g. `bf16` with `E(32)` or
  // `s8` with `E(16)`) are rejected because `TransposePlan` does not
  // widen/narrow between byte widths.
  if (bits_per_pack == byte_width * CHAR_BIT) {
    return true;
  }
  // `byte_width == 1` is permanent (XLA stores sub-byte host values unpacked at
  // 1 byte each). Requiring a full 32-bit word subtile `(32 / bits_per_pack,
  // 1)` is a current `TransposePlan` limitation because its sub-byte
  // interleave/deinterleave kernels only pack full 32-bit words.
  const int64_t expected_subtile[2] = {packing_factor, 1};
  return byte_width == 1 && bits_per_pack < CHAR_BIT && !tilings.empty() &&
         tilings.back().tiling == absl::MakeConstSpan(expected_subtile);
}

// Returns true if an unpacked (`packing_factor == 1`) layout carries a
// trailing `(k, 1)` (`k > 1`) sub-32-bit packing subtile, which TPU treats as
// unpacked.
// TODO(phawkins): Reject invalid `(k, 1)` packing subtiles on unpacked
// layouts once callers and HLO tests with stray subtiles are cleaned up.
bool HasUnpackedPackingSubtile(
    int packing_factor, absl::Span<const TransposePlan::Tiling> tilings) {
  return packing_factor == 1 && tilings.size() > 1 &&
         tilings.back().tiling.size() == 2 && tilings.back().tiling[0] > 1 &&
         tilings.back().tiling[1] == 1;
}

}  // namespace

/* static */ absl::Status TiledLinearizer::ResolveDeviceTilings(
    absl::Span<int64_t const> host_dims, int plan_rank, int64_t elem_byte_width,
    const Layout& device_layout, int bits_per_pack, bool keep_single_1d_tile,
    absl::InlinedVector<int64_t, 6>& storage,
    std::vector<TransposePlan::Tiling>& tilings) {
  absl::Span<const Tile> tiles = device_layout.tiles();
  const int packing_factor = bits_per_pack > 0 ? 32 / bits_per_pack : 0;
  const bool is_single_1d_tile =
      tiles.size() == 1 && tiles[0].dimensions().size() == 1;
  const bool has_subtile_packing =
      packing_factor > 1 && !tiles.empty() && !is_single_1d_tile;
  // Unpacked 1D layouts are treated as flat in both unchunked and chunked
  // paths (preserving legacy handling of over-ranked/multi-level 1D tiles
  // such as `f32[N]{0:T(8,128)}`), keeping a single 1D tile like `T(1024)`
  // only when `keep_single_1d_tile` is set so chunked transfers pad to the
  // tile boundary.
  // TODO(phawkins): Honor or reject multi-level and 2D+ tiles on unpacked 1D
  // layouts instead of silently flattening them.
  if (plan_rank == 1 && !has_subtile_packing &&
      !(keep_single_1d_tile && is_single_1d_tile)) {
    return absl::OkStatus();
  }

  size_t total_dims = 0;
  tilings.reserve(tiles.size() + (has_subtile_packing ? 1 : 0));
  for (const Tile& tile : tiles) {
    absl::Span<int64_t const> dims = tile.dimensions();
    tilings.push_back(TransposePlan::Tiling{dims});
    if (absl::c_linear_search(dims, Tile::kMatchDimension)) {
      total_dims += dims.size();
    }
  }

  const bool infer_subtile =
      has_subtile_packing &&
      (tilings.size() == 1 || (plan_rank == 1 && !tilings.empty() &&
                               tilings.back().tiling.size() == 1));
  const bool replace_mismatched_subtile =
      has_subtile_packing && !infer_subtile &&
      bits_per_pack == elem_byte_width * CHAR_BIT && tilings.size() > 1 &&
      tilings.back().tiling.size() == 2 && tilings.back().tiling[0] > 1 &&
      tilings.back().tiling[0] != packing_factor &&
      tilings.back().tiling[1] == 1;
  const size_t storage_needed =
      total_dims + ((infer_subtile || replace_mismatched_subtile) ? 2 : 0);
  if (storage_needed > 0) {
    // Reserve once before pushing so earlier spans into `storage` remain valid.
    storage.reserve(storage_needed);
  }
  if (total_dims > 0) {
    // Resolve innermost to outermost so `kMatchDimension` rounds up to the next
    // finer tile extent.
    absl::Span<int64_t const> m2m = device_layout.minor_to_major();
    for (int t = static_cast<int>(tiles.size()) - 1; t >= 0; --t) {
      absl::Span<int64_t const> dims = tiles[t].dimensions();
      if (!absl::c_linear_search(dims, Tile::kMatchDimension)) {
        continue;
      }
      const size_t start = storage.size();
      for (size_t i = 0; i < dims.size(); ++i) {
        int64_t d = dims[i];
        if (d == Tile::kMatchDimension) {
          const size_t minor = dims.size() - 1 - i;
          int64_t finer_d = 1;
          if (t + 1 < static_cast<int>(tiles.size())) {
            absl::Span<int64_t const> finer = tilings[t + 1].tiling;
            if (minor < finer.size()) {
              finer_d = finer[finer.size() - 1 - minor];
            }
          }
          const int64_t extent = minor < m2m.size() ? host_dims[m2m[minor]] : 1;
          d = RoundUpTo(std::max<int64_t>(extent, 1),
                        std::max<int64_t>(finer_d, 1));
        }
        storage.push_back(d);
      }
      tilings[t] =
          TransposePlan::Tiling{absl::MakeConstSpan(storage).subspan(start)};
    }
  }

  // TODO(phawkins): Also validate `bits_per_pack` against `elem_byte_width`
  // when `!has_subtile_packing` (e.g. `E(32)` widened layouts and single-tile
  // 1D layouts with mismatched `element_size_in_bits`).
  if (has_subtile_packing) {
    if (infer_subtile || replace_mismatched_subtile) {
      // TODO(phawkins): Require callers to pass `(packing_factor, 1)`
      // explicitly instead of inferring it on `T(8, 128)` / 1D `T(1024)(128)`
      // or rewriting mismatched `(k, 1)` subtiles (e.g., legacy HLO tests with
      // `bf16[...]:T(8,128)(4,1)` where `packing_factor == 2`). Callers with
      // odd `kMatchDimension` (`d`) extents must pass `(packing_factor, 1)`
      // explicitly so `ShapeUtil::ArraySize` rounds up to match.
      storage.push_back(packing_factor);
      storage.push_back(1);
      const TransposePlan::Tiling subtile{absl::MakeConstSpan(storage).last(2)};
      if (infer_subtile) {
        tilings.push_back(subtile);
      } else {
        tilings.back() = subtile;
      }
    }
    if (!IsValidSubtilePacking(tilings, elem_byte_width, bits_per_pack,
                               packing_factor)) {
      return absl::UnimplementedError(absl::StrCat(
          "Unsupported subtile-packed layout: ", device_layout.ToString()));
    }
  } else if (plan_rank > 1 &&
             HasUnpackedPackingSubtile(packing_factor, tilings)) {
    // TODO(phawkins): Reject stray (k, 1) packing subtiles on unpacked 32-bit
    // layouts once callers and HLO tests are cleaned up.
    tilings.pop_back();
  }
  return absl::OkStatus();
}

/* static */ absl::Status TiledLinearizer::LinearizeUsingTransposeInto(
    absl::Span<uint8_t> dest, const void* data, const Shape& host_shape,
    absl::Span<int64_t const> byte_strides, const Layout& device_layout,
    bool set_padding_to_nan, absl::Span<const uint32_t> dynamic_sizes,
    const TiledLinearizer::ParallelismOptions& parallelism_options) {
  int64_t byte_width = primitive_util::ByteWidth(host_shape.element_type());
  int64_t prefix_size =
      dynamic_sizes.empty()
          ? 0
          : device_layout.dynamic_shape_metadata_prefix_bytes();
  TF_RET_CHECK(prefix_size % sizeof(uint32_t) == 0);
  TF_RET_CHECK(dest.size() >= prefix_size);
  int64_t size_in_bytes = dest.size() - prefix_size;
  TF_RET_CHECK(size_in_bytes % sizeof(uint32_t) == 0);
  TF_RET_CHECK(reinterpret_cast<uintptr_t>(dest.data()) % alignof(uint32_t) ==
               0);

  absl::Span<const Tile> tiles = device_layout.tiles();
  const int bits_per_pack =
      device_layout.element_size_in_bits() != 0
          ? static_cast<int>(device_layout.element_size_in_bits())
          : static_cast<int>(std::min<int64_t>(byte_width * 8, 32));
  const uint8_t pad_byte = set_padding_to_nan ? kPadByte : uint8_t{0};
  // Contiguous, byte-aligned single-tile 1D layouts (such as
  // `f32[N]{0:T(1024)}` or SparseCore `bf16[N]{0:T(256)E(16)}`) need no
  // element reordering. Copy directly up to 64 MiB to skip the
  // `TransposePlan` cache lookup, mirroring `Delinearize`; larger arrays fall
  // through to parallelize.
  static constexpr int64_t kFastPathMaxBytes = int64_t{1} << 26;
  if (byte_width <= 4 && bits_per_pack == byte_width * CHAR_BIT &&
      host_shape.dimensions().size() == 1 && tiles.size() == 1 &&
      tiles[0].dimensions().size() == 1 && byte_strides.size() == 1 &&
      byte_strides[0] == byte_width) {
    const int64_t payload_bytes = host_shape.dimensions(0) * byte_width;
    if (payload_bytes <= kFastPathMaxBytes) {
      if (prefix_size > 0) {
        gtl::c_memset_n(dest, pad_byte, prefix_size);
      }
      absl::Span<uint8_t> dst = dest.subspan(prefix_size);
      TF_RET_CHECK(dst.size() >= static_cast<size_t>(payload_bytes));
      if (payload_bytes > 0) {
        std::memcpy(dst.data(), data, payload_bytes);
      }
      if (dst.size() > static_cast<size_t>(payload_bytes)) {
        gtl::c_memset_n(dst.subspan(payload_bytes), pad_byte,
                        dst.size() - static_cast<size_t>(payload_bytes));
      }
      if (!dynamic_sizes.empty()) {
        absl::c_copy(dynamic_sizes,
                     tsl::safe_reinterpret_cast<uint32_t*>(dest.data()));
      }
      return absl::OkStatus();
    }
  }

  int ndim = host_shape.dimensions().size();

  absl::InlinedVector<int64_t, 4> input_strides(ndim);
  absl::c_copy(byte_strides, input_strides.begin());

  absl::InlinedVector<int64_t, 4> permutation;
  permutation.reserve(ndim + 2);

  absl::Span<int64_t const> dims;
  absl::InlinedVector<int64_t, 4> tmp_dims;
  int64_t transpose_byte_width = byte_width;
  TransposePlan::Transformation transformation =
      TransposePlan::Transformation::kNone;
  if (byte_width <= 4) {
    dims = host_shape.dimensions();
    // For scalars, add a size-1 dimension because the tiling will have 1
    // dimension.
    if (ndim == 0) {
      tmp_dims = {1};
      input_strides = {byte_width};
      permutation = {0};
      ++ndim;
      dims = tmp_dims;
    }
  } else if (byte_width == 8) {
    // For 8-byte types, change the element size to 4 bytes, add a trailing
    // input dimension [..., 2], and transpose it to an output major dimension.
    static_assert(std::endian::native == std::endian::little);
    TF_RET_CHECK(device_layout.split_configs().empty());
    // Add a size-1 dimension for scalars, since it becomes a tiled dimension.
    if (ndim == 0) {
      tmp_dims = {1, 2};
      input_strides = {8, 4};
      permutation = {1, 0};
      ++ndim;
    } else {
      tmp_dims.resize(ndim + 1);
      absl::c_copy(host_shape.dimensions(), tmp_dims.begin());
      tmp_dims.back() = 2;
      permutation.push_back(ndim);
      input_strides.push_back(4);
    }
    transpose_byte_width = 4;
    dims = tmp_dims;
    if (host_shape.element_type() == F64) {
      transformation = TransposePlan::Transformation::kF64ToEf57;
    }
  } else {
    // For C128 (16-byte complex of two F64s), split into four 4-byte components
    // [..., 2 (real/imag), 2 (hi/lo)] and transpose them to major output
    // dimensions [2, 2, ...].
    static_assert(std::endian::native == std::endian::little);
    TF_RET_CHECK(device_layout.split_configs().empty());
    TF_RET_CHECK(byte_width == 16 && host_shape.element_type() == C128)
        << byte_width;
    if (ndim == 0) {
      tmp_dims = {1, 2, 2};
      input_strides = {16, 8, 4};
      permutation = {1, 2, 0};
      ++ndim;
    } else {
      tmp_dims.assign(host_shape.dimensions().begin(),
                      host_shape.dimensions().end());
      tmp_dims.insert(tmp_dims.end(), {2, 2});
      permutation.insert(permutation.end(), {ndim, ndim + 1});
      input_strides.insert(input_strides.end(), {8, 4});
    }
    transpose_byte_width = 4;
    dims = tmp_dims;
    transformation = TransposePlan::Transformation::kF64ToEf57;
  }

  absl::Span<int64_t const> minor_to_major = device_layout.minor_to_major();
  for (auto it = minor_to_major.rbegin(); it != minor_to_major.rend(); ++it) {
    permutation.push_back(*it);
  }

  absl::InlinedVector<int64_t, 6> tiling_storage;
  std::vector<TransposePlan::Tiling> output_tiling;
  ABSL_RETURN_IF_ERROR(ResolveDeviceTilings(
      host_shape.dimensions(), static_cast<int>(dims.size()),
      transpose_byte_width, device_layout, bits_per_pack,
      /*keep_single_1d_tile=*/false, tiling_storage, output_tiling));

  TransposePlan::Options options;
  options.elem_size_in_bytes = transpose_byte_width;
  options.dims = dims;
  options.permutation = permutation;
  options.input_striding = TransposePlan::Striding{input_strides};
  options.output_tiling = std::move(output_tiling);
  if (bits_per_pack > 0 && bits_per_pack < 8) {
    options.dest_bits_per_element = bits_per_pack;
  }
  options.transformation = transformation;
  options.num_threads = parallelism_options.max_parallelism;
  options.tile_padding = pad_byte;
  std::shared_ptr<TransposePlan> plan;
  {
    absl::MutexLock lock(linearizer_cache->mu);
    ABSL_ASSIGN_OR_RETURN(plan, linearizer_cache->cache.GetOrCreate(options));
  }

  if (prefix_size > 0) {
    gtl::c_memset_n(dest, pad_byte, prefix_size);
  }

  absl::Span<uint8_t> dst = dest.subspan(prefix_size);

  // `TransposePlan` writes and pads the tiled output `[0, tiled_bytes)`. Fill
  // any trailing padding in `dst` beyond that, such as
  // `tail_padding_alignment_in_elements` or 1D padding.
  const size_t tiled_elems = static_cast<size_t>(plan->OutputNumElems());
  const size_t tiled_bytes =
      options.dest_bits_per_element.has_value()
          ? CeilOfRatio<size_t>(tiled_elems * *options.dest_bits_per_element,
                                CHAR_BIT)
          : tiled_elems * transpose_byte_width;
  if (byte_width > 4) {
    const size_t num_planes =
        static_cast<size_t>(byte_width) / sizeof(uint32_t);
    const size_t align_bytes =
        static_cast<size_t>(
            device_layout.tail_padding_alignment_in_elements()) *
        sizeof(uint32_t);
    TF_RET_CHECK((tiled_bytes / num_planes) % align_bytes == 0);
    if (!tiling_storage.empty()) {
      // `kMatchDimension` layouts must not carry extra per-plane granule slack.
      TF_RET_CHECK(dst.size() == tiled_bytes);
    }
  }
  TF_RET_CHECK(dst.size() >= tiled_bytes);
  if (dst.size() > tiled_bytes) {
    gtl::c_memset(dst.subspan(tiled_bytes), pad_byte);
  }
  if (plan->Parallelism() <= 1) {
    plan->Execute(data, dst.data());
  } else {
    parallelism_options.run_plan(*plan, data, dst.data());
  }

  if (!dynamic_sizes.empty()) {
    absl::c_copy(dynamic_sizes,
                 tsl::safe_reinterpret_cast<uint32_t*>(dest.data()));
  }

  return absl::OkStatus();
}

namespace {

template <int kPackingFactor>
ABSL_ATTRIBUTE_FUNC_ALIGN(64)
absl::Status
    DelinearizeR1(const Shape& literal_shape, absl::Span<const uint32_t> values,
                  const Layout& device_layout, MutableLiteralBase* literal) {
  CHECK(!HasLinearLayout(device_layout));
  DCHECK(literal_shape.IsArray());
  DCHECK_EQ(literal_shape.dimensions().size(), 1);
#ifndef NDEBUG
  CreateGarbageFilledLiteral(literal_shape, literal);
#endif
  auto output = GetLiteralAsMutableSpan(literal);
  const auto tiles = device_layout.tiles();
  if (tiles.size() <= 1) {
    // Transfer in host layout or 1D SparseCore layout. No subtile pack/unpack.
    RepackFromSparseCoreLayout<kPackingFactor>(values, output);
    return absl::OkStatus();
  }
  const auto lane_tile_dims = tiles[tiles.size() - 2].dimensions();
  TF_RET_CHECK(!lane_tile_dims.empty());
  return TcLaneCountSwitch(
      [&](auto kLaneCount) {
        RepackToHostLayout<kPackingFactor, kLaneCount>(values, output);
      },
      lane_tile_dims.back());
}

}  // namespace

/* static */ ABSL_ATTRIBUTE_FUNC_ALIGN(64) absl::Status
    TiledLinearizer::Delinearize(
        const Shape& literal_shape, absl::Span<const uint8_t> data,
        const Layout& device_layout, MutableLiteralBase* literal,
        const TiledLinearizer::ParallelismOptions& parallelism_options) {
  tsl::profiler::TraceMe trace_me(
      [&] {
        return tsl::profiler::TraceMeEncode(
            "Delinearize", {{"shape", literal_shape.ToString()},
                            {"layout", device_layout.ToString()}});
      },
      /*level=*/2);
  if (literal_shape.IsToken()) {
    return absl::OkStatus();
  }
  if (!literal_shape.IsArray()) {
    return Unimplemented("Unsupported shape for Delinearize.");
  }
  TF_RET_CHECK(reinterpret_cast<uintptr_t>(data.data()) % alignof(uint32_t) ==
               0);
  VLOG(2) << "delinearized: " << ShapeUtil::HumanString(literal_shape) << " @ "
          << LayoutUtil::HumanString(device_layout) << " {"
          << FormatLinearizedLiteral(
                 literal_shape,
                 absl::MakeConstSpan(
                     tsl::safe_reinterpret_cast<const uint32_t*>(data.data()),
                     data.size() / sizeof(uint32_t)))
          << "}";
  // Zero-element arrays carry no tiles in their device layout and have nothing
  // to delinearize.
  if (ShapeUtil::IsZeroElementArray(literal_shape)) {
    return absl::OkStatus();
  }
  DCHECK_OK(LayoutUtil::ValidateLayoutForShape(device_layout, literal_shape));
  TF_RET_CHECK(!device_layout.tiles().empty());

#ifndef NDEBUG
  CreateGarbageFilledLiteral(literal_shape, literal);
#endif

  // The fast path does not parallelize. Above a certain size it's worth using
  // the transpose plan to get parallelism.
  static const int64_t kFastPathMaxBytes = int64_t{1} << 26;
  int64_t size_bytes = literal->size_bytes();
  const int64_t byte_width =
      primitive_util::ByteWidth(literal_shape.element_type());

  const int64_t element_size_in_bits =
      device_layout.element_size_in_bits() != 0
          ? device_layout.element_size_in_bits()
          : ShapeUtil::ByteSizeOfPrimitiveType(literal_shape.element_type()) *
                CHAR_BIT;
  const int bits_per_pack =
      static_cast<int>(std::min<int64_t>(element_size_in_bits, 32));
  const int packing_factor = bits_per_pack > 0 ? 32 / bits_per_pack : 0;

  absl::Span<const Tile> tiles = device_layout.tiles();
  const bool is_unpacked_1d = literal_shape.dimensions().size() == 1 &&
                              tiles.size() == 1 &&
                              tiles[0].dimensions().size() == 1 &&
                              element_size_in_bits == byte_width * CHAR_BIT;
  if (byte_width <= 4 && packing_factor > 0 && packing_factor <= 4 &&
      (is_unpacked_1d || (HasLinearLayout(device_layout) &&
                          Layout::Equal().MinorToMajorOnly()(
                              device_layout, literal_shape.layout()))) &&
      size_bytes <= kFastPathMaxBytes) {
    TF_RET_CHECK(data.size() >= static_cast<size_t>(size_bytes));
    std::memcpy(literal->untyped_data(), data.data(), size_bytes);
    return absl::OkStatus();
  }

  // Small packed 1D arrays use DelinearizeR1 to avoid TransposePlan
  // cache-lookup overhead; larger arrays route through TransposePlan.
  static constexpr int64_t kR1FastPathMaxBytes = 128 << 10;
  const int64_t expected_subtile[2] = {packing_factor, 1};
  // TODO(phawkins): Validate `element_size_in_bits` against `byte_width`,
  // require outer 1D tile divisibility by `128 * packing_factor`, and check
  // `data.size()` before calling `DelinearizeR1` (or delete `DelinearizeR1`).
  if (byte_width <= 4 && element_size_in_bits > 0 &&
      32 % element_size_in_bits == 0 &&
      literal_shape.dimensions().size() == 1 &&
      !HasLinearLayout(device_layout) && size_bytes <= kR1FastPathMaxBytes &&
      ((tiles.size() == 1 && tiles[0].dimensions().size() == 1) ||
       (tiles.size() >= 2 &&
        tiles.back().dimensions() == absl::MakeConstSpan(expected_subtile) &&
        tiles[tiles.size() - 2].dimensions().size() == 1 &&
        tiles[tiles.size() - 2].dimensions()[0] == 128))) {
    auto values = absl::MakeConstSpan(
        tsl::safe_reinterpret_cast<const uint32_t*>(data.data()),
        data.size() / sizeof(uint32_t));
    return ElementPackingFactorSwitch<absl::Status>(
        [&](auto kPackingFactor) {
          return DelinearizeR1<kPackingFactor>(literal_shape, values,
                                               device_layout, literal);
        },
        packing_factor);
  }

  static_assert(std::endian::native == std::endian::little);
  const int ndim = static_cast<int>(literal_shape.dimensions().size());
  const int lead_dims = byte_width <= 4 ? 0 : (byte_width == 8 ? 1 : 2);
  int64_t transpose_byte_width = byte_width;
  TransposePlan::Transformation transformation =
      TransposePlan::Transformation::kNone;
  if (lead_dims > 0) {
    // Inverse of the H2D 64-bit / 128-bit split: transpose device `[2, ...]`
    // (or `[2, 2, ...]` for C128) of 4-byte components into host `[..., 2]`
    // (or `[..., 2, 2]`), converting ef57 float pairs back to F64.
    TF_RET_CHECK(device_layout.split_configs().empty());
    TF_RET_CHECK(byte_width == 8 ||
                 (byte_width == 16 && literal_shape.element_type() == C128))
        << byte_width;
    transpose_byte_width = 4;
    if (literal_shape.element_type() == F64 ||
        literal_shape.element_type() == C128) {
      transformation = TransposePlan::Transformation::kEf57ToF64;
    }
  }

  absl::InlinedVector<int64_t, 4> input_dims;
  absl::InlinedVector<int64_t, 4> permutation;
  if (ndim == 0) {
    input_dims.assign(lead_dims, 2);
    input_dims.push_back(1);
    permutation.push_back(lead_dims);
    for (int k = 0; k < lead_dims; ++k) {
      permutation.push_back(k);
    }
  } else {
    input_dims.resize(lead_dims + ndim);
    permutation.resize(ndim + lead_dims);
    for (int k = 0; k < lead_dims; ++k) {
      input_dims[k] = 2;
      permutation[ndim + k] = k;
    }
    absl::InlinedVector<int64_t, 4> logical_to_phys(ndim);
    int phys_dim = lead_dims + ndim;
    for (int logical_dim : device_layout.minor_to_major()) {
      --phys_dim;
      logical_to_phys[logical_dim] = phys_dim;
      input_dims[phys_dim] = literal_shape.dimensions(logical_dim);
    }
    // minor_to_major maps from physical dim to logical dim.
    // permutation maps from output physical dims to input physical dims.
    int out_dim = ndim;
    for (int dim : literal_shape.layout().minor_to_major()) {
      permutation[--out_dim] = logical_to_phys[dim];
    }
  }

  absl::InlinedVector<int64_t, 6> tiling_storage;
  std::vector<TransposePlan::Tiling> input_tiling;
  ABSL_RETURN_IF_ERROR(ResolveDeviceTilings(
      literal_shape.dimensions(), static_cast<int>(input_dims.size()),
      transpose_byte_width, device_layout, bits_per_pack,
      /*keep_single_1d_tile=*/false, tiling_storage, input_tiling));

  TransposePlan::Options options;
  options.elem_size_in_bytes = transpose_byte_width;
  options.dims = input_dims;
  options.permutation = permutation;
  options.input_tiling = std::move(input_tiling);
  if (bits_per_pack > 0 && bits_per_pack < 8) {
    options.src_bits_per_element = bits_per_pack;
  }
  options.transformation = transformation;
  options.num_threads = parallelism_options.max_parallelism;
  std::shared_ptr<TransposePlan> plan;
  {
    absl::MutexLock lock(linearizer_cache->mu);
    ABSL_ASSIGN_OR_RETURN(plan, linearizer_cache->cache.GetOrCreate(options));
  }
  if (lead_dims > 0) {
    const size_t num_planes = size_t{1} << lead_dims;
    const size_t tiled_bytes =
        static_cast<size_t>(plan->InputNumElems()) * transpose_byte_width;
    const size_t align_bytes =
        static_cast<size_t>(
            device_layout.tail_padding_alignment_in_elements()) *
        sizeof(uint32_t);
    TF_RET_CHECK((tiled_bytes / num_planes) % align_bytes == 0);
    TF_RET_CHECK(tiling_storage.empty() ? data.size() >= tiled_bytes
                                        : data.size() == tiled_bytes);
  }

  // TODO(phawkins): Check `data.size() >= tiled_bytes` for `lead_dims == 0`
  // too (pre-existing gap).
  if (plan->Parallelism() <= 1) {
    plan->Execute(data.data(), literal->untyped_data());
  } else {
    parallelism_options.run_plan(*plan, data.data(), literal->untyped_data());
  }
  return absl::OkStatus();
}

}  // namespace xla
