/* Copyright 2021 The OpenXLA Authors.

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

#include "xla/pjrt/transpose.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ostream>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/base/optimization.h"
#include "absl/cleanup/cleanup.h"
#include "absl/flags/flag.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/log/log_streamer.h"
#include "absl/numeric/int128.h"
#include "absl/random/random.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "hwy/per_target.h"
#include "hwy/targets.h"
#include "xla/array.h"
#include "xla/ef57.h"
#include "xla/hlo/testlib/test.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/permutation_util.h"
#include "xla/pjrt/transpose_kernels.h"
#include "xla/pjrt/transpose_ops.h"
#include "xla/pjrt/transpose_plan.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tsl/lib/core/status_test_util.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/platform/test_benchmark.h"
#include "xla/tsl/platform/threadpool.h"
#include "xla/tsl/protobuf/error_codes.pb.h"
#include "xla/types.h"
#include "xla/util.h"

ABSL_FLAG(int, transpose_num_random_testcases, 30,
          "Number of random testcases");

namespace xla {

// Number of bs x bs tiles along each dimension of the macroblocks used by the
// macro-kernel test and benchmark.
template <typename T, int bs>
constexpr int BenchmarkOuterBlockSize() {
  return std::max<int>(1, kMaxOuterBlockSizeBytes / (bs * sizeof(T)));
}

TEST(TransposeTest, ChooseLoopOrderInterleaving) {
  using Loop = transpose_internal::Loop;
  std::vector<Loop> loops;
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/10, /*lda=*/1000, /*ldb=*/1000});
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/10, /*ldb=*/10});
  loops.push_back(
      Loop{/*group_id=*/1, /*unit_size=*/10, /*lda=*/500, /*ldb=*/500});
  loops.push_back(Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/5, /*ldb=*/5});

  transpose_internal::ChooseLoopOrder(loops);

  // The test verifies that we order tile interiors after tile exteriors.
  ASSERT_EQ(loops.size(), 4);
  EXPECT_EQ(loops[0].group_id, 0);
  EXPECT_EQ(loops[0].unit_size, 10);
  EXPECT_EQ(loops[1].group_id, 1);
  EXPECT_EQ(loops[1].unit_size, 10);
  EXPECT_EQ(loops[2].group_id, 0);
  EXPECT_EQ(loops[2].unit_size, 1);
  EXPECT_EQ(loops[3].group_id, 1);
  EXPECT_EQ(loops[3].unit_size, 1);
}

TEST(TransposeTest, ChooseLoopOrderHardConstraints) {
  using Loop = transpose_internal::Loop;
  std::vector<Loop> loops;
  // Group 0: Exterior
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/10, /*lda=*/10, /*ldb=*/10});
  // Group 0: Interior (larger stride wants it outer, hard constraint blocks it)
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/1000, /*ldb=*/1000});

  // Group 1: Memcpy inner dim (must be last)
  loops.push_back(Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/1, /*ldb=*/1});

  // Group 2: Regular loop
  loops.push_back(
      Loop{/*group_id=*/2, /*unit_size=*/1, /*lda=*/50, /*ldb=*/50});

  transpose_internal::ChooseLoopOrder(
      loops, /*bounds=*/{}, transpose_internal::ChunkContiguity::kNone,
      /*is_identity_permutation=*/false, /*elem_size_in_bytes=*/1);

  ASSERT_EQ(loops.size(), 4);

  EXPECT_EQ(loops[0].group_id, 2);

  EXPECT_EQ(loops[1].group_id, 0);
  EXPECT_EQ(loops[1].unit_size, 10);

  EXPECT_EQ(loops[2].group_id, 0);
  EXPECT_EQ(loops[2].unit_size, 1);

  EXPECT_EQ(loops[3].group_id, 1);
}

TEST(TransposeTest, RemoveTrivialLoops) {
  using GroupBounds = transpose_internal::GroupBounds;
  using Loop = transpose_internal::Loop;
  std::vector<GroupBounds> bounds = {{1, 1}, {10, 10}, {10, 10}, {5, 8}};
  std::vector<Loop> loops;
  // Exterior loop, trivial (size 1)
  loops.push_back(Loop{/*group_id=*/0, /*unit_size=*/1});
  // Exterior loop, trivial (1 tile: alloc == unit_size == 10)
  loops.push_back(Loop{/*group_id=*/1, /*unit_size=*/10});
  // Exterior loop, non-trivial
  loops.push_back(Loop{/*group_id=*/2, /*unit_size=*/2});
  // Single partial tile: exterior dropped, interior kept.
  loops.push_back(Loop{/*group_id=*/3, /*unit_size=*/8});
  loops.push_back(Loop{/*group_id=*/3, /*unit_size=*/1});

  transpose_internal::RemoveTrivialLoops(loops, bounds);

  ASSERT_EQ(loops.size(), 2);
  EXPECT_EQ(loops[0].group_id, 2);
  EXPECT_EQ(loops[0].unit_size, 2);
  EXPECT_EQ(loops[1].group_id, 3);
  EXPECT_EQ(loops[1].unit_size, 1);
}

TEST(TransposeTest, CoalesceLoops) {
  using GroupBounds = transpose_internal::GroupBounds;
  using Loop = transpose_internal::Loop;
  std::vector<Loop> loops;
  std::vector<GroupBounds> bounds;

  // Case 1: Compatible independent loops merge into the outer loop's group.
  // Outer: size 4, stride 20 (inner size 5 * inner stride 4)
  bounds = {{4, 4}, {5, 5}};
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/20, /*ldb=*/400});
  // Inner: size 5, stride 4
  loops.push_back(Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/4, /*ldb=*/80});

  transpose_internal::CoalesceLoops(loops, bounds);

  ASSERT_EQ(loops.size(), 1);
  EXPECT_EQ(loops[0].group_id, 0);
  EXPECT_EQ(transpose_internal::LoopExtent(loops[0], loops, bounds), 20);
  EXPECT_EQ(loops[0].unit_size, 1);
  EXPECT_EQ(loops[0].lda, 4);
  EXPECT_EQ(loops[0].ldb, 80);
  EXPECT_EQ(bounds[0], (GroupBounds{20, 20}));
  EXPECT_EQ(bounds[1], (GroupBounds{0, 0}));

  // Case 2: Incompatible strides
  loops.clear();
  bounds = {{4, 4}, {5, 5}};
  loops.push_back(Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/21,
                       /*ldb=*/400});  // lda mismatch
  loops.push_back(Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/4, /*ldb=*/80});

  transpose_internal::CoalesceLoops(loops, bounds);
  EXPECT_EQ(loops.size(), 2);

  // Case 3: Chain of three compatible independent loops merges into one.
  loops.clear();
  bounds = {{2, 2}, {3, 3}, {4, 4}};
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/48, /*ldb=*/96});
  loops.push_back(
      Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/16, /*ldb=*/32});
  loops.push_back(Loop{/*group_id=*/2, /*unit_size=*/1, /*lda=*/4, /*ldb=*/8});

  transpose_internal::CoalesceLoops(loops, bounds);
  ASSERT_EQ(loops.size(), 1);
  EXPECT_EQ(loops[0].group_id, 0);
  EXPECT_EQ(loops[0].unit_size, 1);
  EXPECT_EQ(transpose_internal::LoopExtent(loops[0], loops, bounds), 24);
  EXPECT_EQ(bounds[0], (GroupBounds{24, 24}));
  EXPECT_EQ(bounds[1], (GroupBounds{0, 0}));
  EXPECT_EQ(bounds[2], (GroupBounds{0, 0}));

  // Case 4: Partial group loops are never coalesced.
  loops.clear();
  bounds = {{15, 16}, {4, 4}};
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/16, /*ldb=*/16});
  loops.push_back(Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/4, /*ldb=*/4});
  transpose_internal::CoalesceLoops(loops, bounds);
  EXPECT_EQ(loops.size(), 2);

  // Case 5: Multi-loop groups are never merged into another group.
  loops.clear();
  bounds = {{16, 16}, {2, 2}};
  loops.push_back(
      Loop{/*group_id=*/0, /*unit_size=*/4, /*lda=*/1000, /*ldb=*/1000});
  loops.push_back(Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/8, /*ldb=*/16});
  loops.push_back(Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/4, /*ldb=*/8});
  transpose_internal::CoalesceLoops(loops, bounds);
  ASSERT_EQ(loops.size(), 3);
  EXPECT_EQ(bounds[0], (GroupBounds{16, 16}));
  EXPECT_EQ(bounds[1], (GroupBounds{2, 2}));
}

TEST(TransposeTest, CacheBlockLoops) {
  using GroupBounds = transpose_internal::GroupBounds;
  using Loop = transpose_internal::Loop;

  // An interior loop of a partial multi-loop group is split into a
  // cache-blocked pair while leaving the large-stride outer loop and contiguous
  // memcpy leaf untouched, preserving strictly descending unit_size order.
  const std::vector<GroupBounds> bounds = {{4799, 4800}, {1000000, 1000000}};
  std::vector<Loop> loops = {
      // Interior loop inside a 1600-element layout tile (`ldb = 512`).
      // Target is 256 KiB -> factor = 262144 / 512 = 512.
      Loop{/*group_id=*/0, /*unit_size=*/1600, /*lda=*/819200, /*ldb=*/819200},
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/512, /*ldb=*/512},
      // Contiguous memcpy leaf is never split.
      Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/4, /*ldb=*/4},
  };
  EXPECT_TRUE(transpose_internal::CacheBlockLoops(loops, bounds,
                                                  /*elem_size_in_bytes=*/4));
  ASSERT_EQ(loops.size(), 4);
  // Outer tile loop unchanged.
  EXPECT_EQ(loops[0].group_id, 0);
  EXPECT_EQ(loops[0].unit_size, 1600);
  EXPECT_EQ(transpose_internal::LoopExtent(loops[0], loops, bounds), 3);
  // Cache-blocked pair inside the 1600-element tile.
  EXPECT_EQ(loops[1].group_id, 0);
  EXPECT_EQ(loops[1].unit_size, 512);
  EXPECT_EQ(transpose_internal::LoopExtent(loops[1], loops, bounds),
            4);  // ceil(1600 / 512)
  EXPECT_EQ(loops[1].ldb, 512 * 512);
  EXPECT_EQ(loops[2].group_id, 0);
  EXPECT_EQ(loops[2].unit_size, 1);
  EXPECT_EQ(transpose_internal::LoopExtent(loops[2], loops, bounds), 512);
  EXPECT_EQ(loops[2].ldb, 512);
  // Memcpy leaf left intact.
  EXPECT_EQ(loops[3].group_id, 1);
  EXPECT_EQ(transpose_internal::LoopExtent(loops[3], loops, bounds), 1000000);

  // A partial tile interior whose valid iterations already fit in one block
  // (`valid = 200 <= factor = 512`) is not split, preserving per-tile padding
  // fusion; the same loop splits once `valid > factor`.
  const std::vector<GroupBounds> small_valid = {{384, 384}, {200, 1600}};
  const std::vector<GroupBounds> large_valid = {{384, 384}, {900, 1600}};
  std::vector<Loop> single_tile = {
      Loop{/*group_id=*/0, /*unit_size=*/128, /*lda=*/512, /*ldb=*/819200},
      Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/512, /*ldb=*/512},
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/4, /*ldb=*/4},
  };
  EXPECT_FALSE(transpose_internal::CacheBlockLoops(single_tile, small_valid,
                                                   /*elem_size_in_bytes=*/4));
  EXPECT_TRUE(transpose_internal::CacheBlockLoops(single_tile, large_valid,
                                                  /*elem_size_in_bytes=*/4));
  EXPECT_EQ(single_tile.size(), 4);

  // A lone non-memcpy-leaf loop with nothing to interleave around is not split.
  const std::vector<GroupBounds> lone_bounds = {{1000, 1000}, {128, 128}};
  std::vector<Loop> lone = {
      Loop{/*group_id=*/0, /*unit_size=*/1, /*lda=*/512, /*ldb=*/512},
      Loop{/*group_id=*/1, /*unit_size=*/1, /*lda=*/4, /*ldb=*/4},
  };
  EXPECT_FALSE(transpose_internal::CacheBlockLoops(lone, lone_bounds,
                                                   /*elem_size_in_bytes=*/4));
}

TEST(TransposeTest, InvalidTilings) {
  TransposePlan::Options options;
  std::vector<int64_t> dims = {3, 4, 5};
  std::vector<int64_t> perm = {0, 1, 2};
  options.elem_size_in_bytes = sizeof(float);
  options.dims = dims;
  options.permutation = perm;
  std::vector<int64_t> input_tiling = {8, 128};
  std::vector<int64_t> output_tiling = {4};
  options.input_tiling = {TransposePlan::Tiling{input_tiling}};
  options.output_tiling = {TransposePlan::Tiling{output_tiling}};
  auto plan = TransposePlan::Create(options);
  EXPECT_EQ(plan.status().code(), tsl::error::UNIMPLEMENTED);
  EXPECT_THAT(
      plan.status().message(),
      testing::HasSubstr(
          "Only one of the input and output may have a non-trivial tiling"));
}

TEST(TransposeTest, LargeDimensions) {
  std::vector<int64_t> dims = {3ll << 30};
  std::vector<int64_t> permutation = {0};

  TransposePlan::Options options;
  options.elem_size_in_bytes = 8;
  options.dims = dims;
  options.permutation = permutation;
  options.transformation = TransposePlan::Transformation::kNone;
  TF_EXPECT_OK(TransposePlan::Create(options).status());
}

// Advances 'indices' in the lexicographical order of the multidimensional
// array with `shape`. Returns false if the end of the array has been reached.
bool BumpIndices(absl::Span<int64_t const> shape, absl::Span<int64_t> indices) {
  CHECK_EQ(shape.size(), indices.size());
  for (int dimno = indices.size() - 1; dimno >= 0; --dimno) {
    if (indices[dimno] + 1 < shape[dimno]) {
      indices[dimno]++;
      // Whenever an index of a dimension is increased, it means that all
      // following dimensions have maxed out, so they must go to 0.
      std::fill(indices.begin() + dimno + 1, indices.end(), 0);
      return true;
    }
  }
  return false;
}

// Reference implementation of XLA's nested tiling rule
// (`LayoutUtil::LinearIndexForNestedTiling`), plus optional outer-tile byte
// striding for `input_striding`.
struct ExpandedAxis {
  int dim;  // `[0, ndim)`, or `< 0` for left-padded size-1 synthetic dims.
  int64_t unit_size;
  int64_t extent;
  int64_t stride;
  bool is_inner;
};

std::vector<ExpandedAxis> ExpandTiling(
    absl::Span<int64_t const> shape,
    absl::Span<const std::vector<int64_t>> tilings, int64_t elem_size_bytes,
    absl::Span<int64_t const> outer_striding = {}) {
  std::vector<ExpandedAxis> axes;
  axes.reserve(shape.size() + tilings.size() * 2);
  for (int d = 0; d < static_cast<int>(shape.size()); ++d) {
    axes.push_back({d, 1, shape[d], 0, false});
  }
  int next_synth = 0;
  for (const auto& tile : tilings) {
    const size_t k = tile.size();
    if (k == 0) {
      continue;
    }
    if (k > axes.size()) {
      const size_t pad = k - axes.size();
      std::vector<ExpandedAxis> synth;
      synth.reserve(pad);
      for (size_t i = 0; i < pad; ++i) {
        synth.push_back({--next_synth, 1, 1, 0, false});
      }
      axes.insert(axes.begin(), synth.begin(), synth.end());
    }
    const size_t base = axes.size() - k;
    std::vector<ExpandedAxis> old(axes.begin() + base, axes.end());
    axes.resize(base);
    for (size_t i = 0; i < k; ++i) {
      if (old[i].is_inner) {
        CHECK_EQ(old[i].extent % tile[i], 0);
      }
      axes.push_back({old[i].dim, old[i].unit_size * tile[i],
                      CeilOfRatio(old[i].extent, tile[i]), 0, old[i].is_inner});
    }
    for (size_t i = 0; i < k; ++i) {
      axes.push_back({old[i].dim, old[i].unit_size, tile[i], 0, true});
    }
  }
  int64_t acc = elem_size_bytes;
  for (int i = static_cast<int>(axes.size()) - 1; i >= 0; --i) {
    axes[i].stride = acc;
    acc *= axes[i].extent;
  }
  if (!outer_striding.empty()) {
    CHECK_EQ(outer_striding.size(), shape.size());
    for (ExpandedAxis& a : axes) {
      if (!a.is_inner && a.dim >= 0) {
        a.stride = outer_striding[a.dim];
      }
    }
  }
  return axes;
}

int64_t IndexToByteOffset(absl::Span<const ExpandedAxis> axes,
                          absl::Span<int64_t const> indices) {
  int64_t offset = 0;
  for (const ExpandedAxis& a : axes) {
    const int64_t idx = (a.dim >= 0) ? indices[a.dim] : 0;
    offset += ((idx / a.unit_size) % a.extent) * a.stride;
  }
  return offset;
}

// Computes the size in bytes of a tiled array.
int64_t SizeOfTiledArray(absl::Span<int64_t const> shape,
                         absl::Span<const std::vector<int64_t>> tilings,
                         absl::Span<int64_t const> striding, int64_t elem_size,
                         int64_t* min_offset = nullptr) {
  for (int64_t dim : shape) {
    if (dim == 0) {
      if (min_offset) {
        *min_offset = 0;
      }
      return 0;
    }
  }
  std::vector<ExpandedAxis> axes =
      ExpandTiling(shape, tilings, elem_size, striding);
  int64_t min_offset_bytes = 0;
  int64_t max_offset_bytes = 0;
  for (const ExpandedAxis& a : axes) {
    const int64_t term = (a.extent - 1) * a.stride;
    if (term > 0) {
      max_offset_bytes += term;
    } else {
      min_offset_bytes += term;
    }
  }
  max_offset_bytes += elem_size;
  if (min_offset) {
    *min_offset = min_offset_bytes;
  }
  return max_offset_bytes - min_offset_bytes;
}

int64_t SizeOfTiledArray(absl::Span<int64_t const> shape,
                         absl::Span<const std::vector<int64_t>> tilings,
                         int64_t elem_size) {
  return SizeOfTiledArray(shape, tilings, /*striding=*/{}, elem_size);
}

// Reference implementation: transpose using Eigen.
template <typename T, int NDIMS>
void TransposeUsingEigenNd(const T* input, T* output,
                           absl::Span<int64_t const> dims,
                           absl::Span<int64_t const> dims_out,
                           absl::Span<int64_t const> permutation) {
  typedef Eigen::TensorMap<
      Eigen::Tensor<T, NDIMS, Eigen::RowMajor, Eigen::DenseIndex>,
      Eigen::Aligned>
      Tensor;
  typedef Eigen::TensorMap<
      Eigen::Tensor<const T, NDIMS, Eigen::RowMajor, Eigen::DenseIndex>,
      Eigen::Aligned>
      ConstTensor;

  Eigen::array<int, NDIMS> p;
  Eigen::DSizes<Eigen::DenseIndex, NDIMS> dims_eigen;
  Eigen::DSizes<Eigen::DenseIndex, NDIMS> dims_out_eigen;
  for (int i = 0; i < NDIMS; ++i) {
    p[i] = permutation[i];
    dims_eigen[i] = dims[i];
    dims_out_eigen[i] = dims_out[i];
  }
  auto x = ConstTensor(input, dims_eigen);
  auto y = Tensor(output, dims_out_eigen);
  y = x.shuffle(p);
}

template <typename T>
void TransposeUsingEigen(const T* input, T* output,
                         absl::Span<int64_t const> dims,
                         absl::Span<int64_t const> dims_out,
                         absl::Span<int64_t const> permutation) {
  switch (dims.size()) {
    case 0:
      return;
    case 1:
      TransposeUsingEigenNd<T, 1>(input, output, dims, dims_out, permutation);
      return;
    case 2:
      TransposeUsingEigenNd<T, 2>(input, output, dims, dims_out, permutation);
      return;
    case 3:
      TransposeUsingEigenNd<T, 3>(input, output, dims, dims_out, permutation);
      return;
    case 4:
      TransposeUsingEigenNd<T, 4>(input, output, dims, dims_out, permutation);
      return;
    default:
      LOG(FATAL) << "Unimplemented Eigen transpose rank";
  }
}

template <typename T>
void FillRandom(absl::Span<T> input) {
  absl::BitGen gen;
  for (auto& val : input) {
    if constexpr (std::is_same_v<T, absl::int128>) {
      val = absl::MakeInt128(absl::Uniform<uint64_t>(gen),
                             absl::Uniform<uint64_t>(gen));
    } else {
      using U = std::make_unsigned_t<T>;
      val = absl::bit_cast<T>(absl::Uniform<U>(gen));
    }
  }
}

// Cross-checks `ExpandTiling` / `IndexToByteOffset` against XLA's
// `LayoutUtil::LinearIndexForNestedTiling` on up to 16 sampled coordinates.
void VerifyAxesMatchLayoutUtil(absl::Span<const int64_t> dims,
                               absl::Span<const std::vector<int64_t>> tilings,
                               int64_t elem_size,
                               absl::Span<const ExpandedAxis> axes) {
  if (tilings.empty()) {
    return;
  }
  int64_t total = 1;
  for (int64_t d : dims) {
    if (d == 0) {
      return;
    }
    total *= d;
  }
  Shape shape = ShapeUtil::MakeShape(S8, dims);
  for (const auto& t : tilings) {
    *shape.mutable_layout()->add_tiles() = Tile(t);
  }
  const int64_t step = std::max<int64_t>(1, (total - 1) / 15);
  std::vector<int64_t> idx(dims.size(), 0);
  for (int64_t linear = 0; linear < total; linear += step) {
    int64_t rem = linear;
    for (int d = static_cast<int>(dims.size()) - 1; d >= 0; --d) {
      idx[d] = rem % dims[d];
      rem /= dims[d];
    }
    EXPECT_EQ(IndexToByteOffset(axes, idx),
              LayoutUtil::LinearIndexForNestedTiling(shape, idx) * elem_size);
  }
}

// Reference implementation of transpose that handles tiling and striding.
template <typename T>
void ReferenceTranspose(absl::Span<int64_t const> dims,
                        absl::Span<int64_t const> permutation,
                        absl::Span<const std::vector<int64_t>> input_tilings,
                        absl::Span<int64_t const> input_striding,
                        absl::Span<const std::vector<int64_t>> output_tilings,
                        absl::Span<const T> input, absl::Span<T> output,
                        int64_t input_base_offset_bytes = 0) {
  if (input.empty() || output.empty()) {
    return;
  }
  std::vector<int64_t> output_dims = Permute(dims, permutation);
  std::vector<ExpandedAxis> input_axes =
      ExpandTiling(dims, input_tilings, sizeof(T), input_striding);
  std::vector<ExpandedAxis> output_axes =
      ExpandTiling(output_dims, output_tilings, sizeof(T));
  if (input_striding.empty()) {
    VerifyAxesMatchLayoutUtil(dims, input_tilings, sizeof(T), input_axes);
  }
  VerifyAxesMatchLayoutUtil(output_dims, output_tilings, sizeof(T),
                            output_axes);
  std::vector<int64_t> indices(dims.size(), 0);
  std::vector<int64_t> output_indices(dims.size());

  const char* input_base =
      reinterpret_cast<const char*>(input.data()) + input_base_offset_bytes;
  char* output_base = reinterpret_cast<char*>(output.data());

  do {
    int64_t input_byte_offset = IndexToByteOffset(input_axes, indices);
    T val;
    std::memcpy(&val, input_base + input_byte_offset, sizeof(T));

    for (size_t i = 0; i < dims.size(); ++i) {
      output_indices[i] = indices[permutation[i]];
    }
    int64_t output_byte_offset = IndexToByteOffset(output_axes, output_indices);
    std::memcpy(output_base + output_byte_offset, &val, sizeof(T));
  } while (BumpIndices(dims, absl::MakeSpan(indices)));
}

struct TransposeTestCase {
  TransposeTestCase(std::vector<int64_t> dims, std::vector<int64_t> permutation,
                    std::vector<int64_t> input_tiling = {},
                    std::vector<int64_t> output_tiling = {},
                    std::vector<int64_t> input_striding = {},
                    std::optional<uint8_t> tile_padding = std::nullopt,
                    std::optional<int> dest_bits_per_element = std::nullopt)
      : dims(std::move(dims)),
        permutation(std::move(permutation)),
        input_striding(std::move(input_striding)),
        tile_padding(tile_padding),
        dest_bits_per_element(dest_bits_per_element) {
    if (!input_tiling.empty()) {
      input_tilings.push_back(std::move(input_tiling));
    }
    if (!output_tiling.empty()) {
      output_tilings.push_back(std::move(output_tiling));
    }
  }

  static TransposeTestCase MultiLevel(
      std::vector<int64_t> dims, std::vector<int64_t> permutation,
      std::vector<std::vector<int64_t>> input_tilings,
      std::vector<std::vector<int64_t>> output_tilings,
      std::vector<int64_t> input_striding = {},
      std::optional<uint8_t> tile_padding = std::nullopt,
      std::optional<int> dest_bits_per_element = std::nullopt) {
    TransposeTestCase tc(std::move(dims), std::move(permutation), {}, {},
                         std::move(input_striding), tile_padding,
                         dest_bits_per_element);
    tc.input_tilings = std::move(input_tilings);
    tc.output_tilings = std::move(output_tilings);
    return tc;
  }

  std::vector<int64_t> dims;
  std::vector<int64_t> permutation;
  std::vector<std::vector<int64_t>> input_tilings;
  std::vector<int64_t> input_striding;
  std::vector<std::vector<int64_t>> output_tilings;
  std::optional<uint8_t> tile_padding;
  std::optional<int> dest_bits_per_element;

  std::string ToString() const {
    auto format_tilings = [](const std::vector<std::vector<int64_t>>& ts) {
      return absl::StrJoin(ts, "", [](std::string* out, const auto& t) {
        absl::StrAppend(out, "(", absl::StrJoin(t, ","), ")");
      });
    };
    return absl::StrFormat(
        "[%s],perm=[%s],tiling=[%s]/[%s],striding=[%s]%s%s",
        absl::StrJoin(dims, ","), absl::StrJoin(permutation, ","),
        format_tilings(input_tilings), format_tilings(output_tilings),
        input_striding.empty() ? "none" : absl::StrJoin(input_striding, ","),
        tile_padding ? absl::StrFormat(",pad=0x%02x", *tile_padding) : "",
        dest_bits_per_element
            ? absl::StrFormat(",bits=%d", *dest_bits_per_element)
            : "");
  }
};

std::ostream& operator<<(std::ostream& os, const TransposeTestCase& test) {
  os << test.ToString();
  return os;
}

std::vector<TransposeTestCase> GetTransposeTestCases() {
  std::vector<TransposeTestCase> cases = {
      TransposeTestCase(/*dims=*/{}, /*permutation=*/{}),
      TransposeTestCase(/*dims=*/{0, 4}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{1}, /*permutation=*/{0}),
      TransposeTestCase(/*dims=*/{4}, /*permutation=*/{0}),
      TransposeTestCase(/*dims=*/{27}, /*permutation=*/{0}),
      TransposeTestCase(/*dims=*/{1, 1}, /*permutation=*/{0, 1}),
      TransposeTestCase(/*dims=*/{1, 1}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{2, 2}, /*permutation=*/{0, 1}),
      TransposeTestCase(/*dims=*/{4, 4}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{4, 4}, /*permutation=*/{0, 1}),
      TransposeTestCase(/*dims=*/{4, 4}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{8, 8}, /*permutation=*/{0, 1}),
      TransposeTestCase(/*dims=*/{8, 8}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{16, 16}, /*permutation=*/{0, 1}),
      TransposeTestCase(/*dims=*/{16, 16}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{11, 15}, /*permutation=*/{0, 1}),
      TransposeTestCase(/*dims=*/{11, 15}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{11, 15, 13}, /*permutation=*/{0, 1, 2}),
      TransposeTestCase(/*dims=*/{11, 15, 13}, /*permutation=*/{0, 2, 1}),
      TransposeTestCase(/*dims=*/{11, 15, 13}, /*permutation=*/{1, 2, 0}),
      TransposeTestCase(/*dims=*/{11, 15, 13}, /*permutation=*/{1, 0, 2}),
      TransposeTestCase(/*dims=*/{11, 15, 13}, /*permutation=*/{2, 0, 1}),
      TransposeTestCase(/*dims=*/{64, 64, 64}, /*permutation=*/{2, 1, 0}),
      TransposeTestCase(/*dims=*/{256, 256, 256}, /*permutation=*/{2, 1, 0}),
      TransposeTestCase(/*dims=*/{4, 8, 16, 32}, /*permutation=*/{3, 1, 0, 2}),
      TransposeTestCase(/*dims=*/{64, 224, 224, 3},
                        /*permutation=*/{3, 1, 2, 0}),

      TransposeTestCase(/*dims=*/{3}, /*permutation=*/{0},
                        /*input_tiling=*/{3}),
      TransposeTestCase(/*dims=*/{3}, /*permutation=*/{0},
                        /*input_tiling=*/{},
                        /*output_tiling=*/{3}),
      TransposeTestCase(/*dims=*/{2, 4, 6}, /*permutation=*/{0, 1, 2},
                        /*input_tiling=*/{},
                        /*output_tiling=*/{2, 3}),
      TransposeTestCase(/*dims=*/{4}, /*permutation=*/{0},
                        /*input_tiling=*/{3}),
      TransposeTestCase(/*dims=*/{5}, /*permutation=*/{0},
                        /*input_tiling=*/{},
                        /*output_tiling=*/{3}),
      TransposeTestCase(/*dims=*/{8}, /*permutation=*/{0},
                        /*input_tiling=*/{},
                        /*output_tiling=*/{3}),
      TransposeTestCase(/*dims=*/{8}, /*permutation=*/{0},
                        /*input_tiling=*/{3},
                        /*output_tiling=*/{}),
      TransposeTestCase(/*dims=*/{29}, /*permutation=*/{0},
                        /*input_tiling=*/{},
                        /*output_tiling=*/{3}),
      TransposeTestCase(/*dims=*/{12, 7}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{4}),
      TransposeTestCase(/*dims=*/{12, 7}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{5}),
      TransposeTestCase(/*dims=*/{12, 7}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{2, 4}),
      TransposeTestCase(/*dims=*/{12, 7}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{5, 2}),
      TransposeTestCase(/*dims=*/{4, 6}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{2, 3},
                        /*output_tiling=*/{}, /*input_striding=*/{512, 128}),
      TransposeTestCase(/*dims=*/{13, 9}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{2, 3},
                        /*output_tiling=*/{}, /*input_striding=*/{0, 0}),
      TransposeTestCase(/*dims=*/{128, 224, 224, 3},
                        /*permutation=*/{3, 1, 2, 0},
                        /*input_tiling=*/{},
                        /*output_tiling=*/{8, 128}),
      TransposeTestCase(/*dims=*/{3, 16, 17, 128},
                        /*permutation=*/{3, 1, 2, 0},
                        /*input_tiling=*/{8, 128},
                        /*output_tiling=*/{}),
      TransposeTestCase(/*dims=*/{129, 1234567},
                        /*permutation=*/{0, 1},
                        /*input_tiling=*/{},
                        /*output_tiling=*/{8, 128}),
      TransposeTestCase(/*dims=*/{21}, /*permutation=*/{0},
                        /*input_tiling=*/{14},
                        /*output_tiling=*/{}, /*input_striding=*/{1488}),
      TransposeTestCase(/*dims=*/{26, 81, 46}, /*permutation=*/{2, 0, 1},
                        /*input_tiling=*/{6, 5, 6},
                        /*output_tiling=*/{},
                        /*input_striding=*/{5000, 4512, 0}),
      TransposeTestCase(/*dims=*/{2, 33554433}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{33554433},
                        /*output_tiling=*/{}),
      // Negative strides
      TransposeTestCase(/*dims=*/{10}, /*permutation=*/{0},
                        /*input_tiling=*/{}, /*output_tiling=*/{},
                        /*input_striding=*/{-4}),
      TransposeTestCase(/*dims=*/{3, 4}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{},
                        /*input_striding=*/{16, -4}),
      TransposeTestCase(/*dims=*/{3, 4}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{},
                        /*input_striding=*/{-16, -4}),

      // Negative strides with tiling
      TransposeTestCase(/*dims=*/{10}, /*permutation=*/{0},
                        /*input_tiling=*/{2}, /*output_tiling=*/{},
                        /*input_striding=*/{-32}),
      TransposeTestCase(/*dims=*/{4, 4}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{2, 2}, /*output_tiling=*/{},
                        /*input_striding=*/{-32, 16}),
      TransposeTestCase(/*dims=*/{97, 44, 98}, /*permutation=*/{0, 2, 1},
                        /*input_tiling=*/{8, 3, 6}, /*output_tiling=*/{},
                        /*input_striding=*/{-18, -4, 0}),
      TransposeTestCase(/*dims=*/{24, 80}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{15, 1}),
      TransposeTestCase(/*dims=*/{51, 85, 63, 1}, /*permutation=*/{0, 3, 2, 1},
                        /*input_tiling=*/{5, 13, 16}, /*output_tiling=*/{},
                        /*input_striding=*/{}),
      TransposeTestCase(/*dims=*/{30, 94, 89, 18, 1, 1},
                        /*permutation=*/{4, 5, 3, 1, 2, 0},
                        /*input_tiling=*/{15, 14}, /*output_tiling=*/{},
                        /*input_striding=*/{-32, -56, 4248, 4784, 0, 3280}),
      TransposeTestCase(
          /*dims=*/{49, 24, 29, 95}, /*permutation=*/{1, 3, 2, 0},
          /*input_tiling=*/{15, 10, 15}, /*output_tiling=*/{},
          /*input_striding=*/{11488, -80, 0, -128}),

      TransposeTestCase(/*dims=*/{67, 16, 75, 5, 15},
                        /*permutation=*/{3, 1, 2, 0, 4},
                        /*input_tiling=*/{9, 3}, /*output_tiling=*/{},
                        /*input_striding=*/{}),
      TransposeTestCase(/*dims=*/{52, 44, 45, 96, 1, 5},
                        /*permutation=*/{5, 4, 2, 3, 1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{},
                        /*input_striding=*/{}),

      // Stride-1 dimension of size 3 in the input or output.
      TransposeTestCase(/*dims=*/{3, 7}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{3, 8}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{3, 15}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{3, 31}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{7, 3}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{8, 3}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{15, 3}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{31, 3}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{3, 256, 256}, /*permutation=*/{1, 2, 0}),
      TransposeTestCase(/*dims=*/{256, 256, 3}, /*permutation=*/{2, 0, 1}),
      TransposeTestCase(/*dims=*/{256, 3}, /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{3, 257, 255}, /*permutation=*/{1, 2, 0}),
      TransposeTestCase(/*dims=*/{257, 255, 3}, /*permutation=*/{2, 0, 1}),
      TransposeTestCase(/*dims=*/{5, 3, 64, 64}, /*permutation=*/{2, 3, 0, 1}),
      TransposeTestCase(/*dims=*/{5, 3, 64, 64}, /*permutation=*/{0, 2, 3, 1}),
      TransposeTestCase(/*dims=*/{5, 64, 64, 3}, /*permutation=*/{0, 3, 1, 2}),

      // Other small stride-1 sizes, including one coalesced from 2 x 3.
      TransposeTestCase(/*dims=*/{5, 256, 256}, /*permutation=*/{1, 2, 0}),
      TransposeTestCase(/*dims=*/{256, 256, 6}, /*permutation=*/{2, 0, 1}),
      TransposeTestCase(/*dims=*/{2, 3, 64, 64}, /*permutation=*/{2, 3, 0, 1}),

      // Output tile padding.
      TransposeTestCase(/*dims=*/{0}, /*permutation=*/{0}, /*input_tiling=*/{},
                        /*output_tiling=*/{128}, /*input_striding=*/{},
                        /*tile_padding=*/uint8_t{0x00}),
      TransposeTestCase(/*dims=*/{5}, /*permutation=*/{0}, /*input_tiling=*/{},
                        /*output_tiling=*/{128}, /*input_striding=*/{},
                        /*tile_padding=*/uint8_t{0xff}),
      TransposeTestCase(/*dims=*/{133}, /*permutation=*/{0},
                        /*input_tiling=*/{}, /*output_tiling=*/{128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0x00}),
      TransposeTestCase(/*dims=*/{3, 5}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0x00}),
      TransposeTestCase(/*dims=*/{260, 19}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xff}),
      TransposeTestCase(/*dims=*/{16, 256}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0x7f}),
      TransposeTestCase(/*dims=*/{24, 80}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{15, 1},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xff}),
      TransposeTestCase(/*dims=*/{130, 3, 11}, /*permutation=*/{1, 2, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{2, 8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0x00}),
      TransposeTestCase(/*dims=*/{11, 130}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{-520, 4},
                        /*tile_padding=*/uint8_t{0xff}),
      TransposeTestCase(/*dims=*/{1, 131072}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0x00}),
      // Batched, transposed, and non-power-of-two partial output tile padding
      // (including outer non-partial small-`ldb` dims outside partial tiles).
      TransposeTestCase(/*dims=*/{3, 11, 130}, /*permutation=*/{0, 1, 2},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xab}),
      TransposeTestCase(/*dims=*/{3, 130, 11}, /*permutation=*/{0, 2, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xcd}),
      TransposeTestCase(/*dims=*/{11, 5, 130}, /*permutation=*/{1, 2, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0x5a}),
      TransposeTestCase(/*dims=*/{130, 11, 5}, /*permutation=*/{1, 0, 2},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xa5}),
      TransposeTestCase(/*dims=*/{19, 23, 17}, /*permutation=*/{2, 0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{4, 7, 11},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0x42}),
      // Sub-element input stride where an outer partial tile loop's scaled
      // stride (`2 * 2 = 4`) equals a 4-byte element size.
      TransposeTestCase(/*dims=*/{5, 3}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{2, 4},
                        /*input_striding=*/{2, 16}),
      TransposeTestCase(/*dims=*/{5, 3}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{2, 4},
                        /*input_striding=*/{2, 16},
                        /*tile_padding=*/uint8_t{0xaa}),
      // Software cache-blocking split of dim 1's top-level loop when dim 1's
      // inner tile loop is coalesced across dimensions with dim 2's inner tile.
      TransposeTestCase(/*dims=*/{990, 60, 4}, /*permutation=*/{1, 2, 0},
                        /*input_tiling=*/{33, 4, 4}, /*output_tiling=*/{}),
      // Software cache-blocking splits combined with partial output tile
      // padding: coalesced row tile-exterior + tile-interior ([8200, 100]),
      // split dimension with its own partial top-level tile ([8203, 100],
      // [100, 8203]), and multi-dimensional coalesced splits.
      TransposeTestCase(/*dims=*/{8200, 100}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xAB}),
      TransposeTestCase(/*dims=*/{8203, 100}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xAB}),
      TransposeTestCase(/*dims=*/{100, 8203}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xAB}),
      TransposeTestCase(/*dims=*/{1, 7, 256}, /*permutation=*/{1, 2, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xFF}),
      TransposeTestCase(/*dims=*/{7, 256, 9, 2}, /*permutation=*/{2, 0, 1, 3},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xFF}),
      // Large partial layout tiles (including multi-block cache splits inside a
      // single tile and single-block partial interiors that skip splitting)
      // and chunked partial multi-level tiling.
      TransposeTestCase(/*dims=*/{200, 100}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{1600, 128}),
      TransposeTestCase(/*dims=*/{200, 100}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{1600, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase(/*dims=*/{100, 900}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{1600, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase(/*dims=*/{900, 300}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{1000, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{901, 300}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{1600, 128}, {2, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase(/*dims=*/{2000, 100}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{1600, 128}, /*output_tiling=*/{}),
      // Evenly-divided and single-tile partial 2-level dimensions whose inner
      // tile loop can be split across threads.
      TransposeTestCase(/*dims=*/{16, 128}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{7, 128}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {2, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{7, 128}, /*permutation=*/{0, 1},
          /*input_tilings=*/{{8, 128}, {2, 1}}, /*output_tilings=*/{}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{7, 100}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {2, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{7, 100}, /*permutation=*/{0, 1},
          /*input_tilings=*/{{8, 128}, {2, 1}}, /*output_tilings=*/{}),
      // Pure-padding trailing sub-tile (`alloc - valid == unit_size`, stays
      // serial), sub-byte-aligned single-tile 2-level split, negative-stride
      // single-tile 2-level split, contiguous sub-tile above an interleave
      // leaf, and cache-blocked partial output tile with sub-byte packing.
      TransposeTestCase::MultiLevel(
          /*dims=*/{6, 100}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {2, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{6, 128}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {4, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0xaa}, /*dest_bits_per_element=*/4),
      TransposeTestCase::MultiLevel(
          /*dims=*/{7, 70}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {2, 1}},
          /*input_striding=*/{-1120, 16}, /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{5, 100}, /*permutation=*/{1, 0}, /*input_tilings=*/{},
          /*output_tilings=*/{{1, 8}, {1, 2}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0xaa}),
      TransposeTestCase(/*dims=*/{100, 1200}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{1600, 512},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0xaa},
                        /*dest_bits_per_element=*/4),
      // Multi-level TPU sublane-packed layouts (matching 4-, 2-, and 1-bit
      // packing factors as well as 8/16-bit types), both same-order and
      // transposed, with partial tiles and padding.
      TransposeTestCase::MultiLevel({13, 130}, {0, 1}, {}, {{8, 128}, {8, 1}},
                                    {}, uint8_t{0x05}),
      TransposeTestCase::MultiLevel({13, 130}, {0, 1}, {{8, 128}, {8, 1}}, {}),
      TransposeTestCase::MultiLevel({19, 130}, {0, 1}, {},
                                    {{16, 128}, {8, 64}, {2, 1}}, {},
                                    uint8_t{0xaa}),
      TransposeTestCase::MultiLevel({19, 130}, {0, 1},
                                    {{16, 128}, {8, 64}, {2, 1}}, {}),
      TransposeTestCase::MultiLevel({19, 70}, {0, 1}, {}, {{8, 32}, {4, 1}}, {},
                                    uint8_t{0xaa}),
      TransposeTestCase::MultiLevel({19, 70}, {0, 1}, {{8, 32}, {4, 1}}, {}),
      TransposeTestCase::MultiLevel({13, 130}, {1, 0}, {}, {{8, 128}, {8, 1}},
                                    {}, uint8_t{0x05}),
      TransposeTestCase::MultiLevel({13, 130}, {1, 0}, {{8, 128}, {8, 1}}, {}),
      TransposeTestCase::MultiLevel({17, 130}, {0, 1}, {}, {{16, 128}, {16, 1}},
                                    {}, uint8_t{0x03}),
      TransposeTestCase::MultiLevel({17, 130}, {0, 1}, {{16, 128}, {16, 1}},
                                    {}),
      TransposeTestCase::MultiLevel({33, 130}, {0, 1}, {}, {{32, 128}, {32, 1}},
                                    {}, uint8_t{0x01}),
      TransposeTestCase::MultiLevel({33, 130}, {0, 1}, {{32, 128}, {32, 1}},
                                    {}),
      TransposeTestCase::MultiLevel({3, 11, 130}, {0, 1, 2}, {},
                                    {{8, 128}, {8, 1}}, {}, uint8_t{0x0a}),
      TransposeTestCase::MultiLevel({3, 11, 130}, {0, 1, 2}, {{8, 128}, {8, 1}},
                                    {}),
      TransposeTestCase::MultiLevel({3, 11, 130}, {1, 0, 2}, {},
                                    {{8, 128}, {8, 1}}, {}, uint8_t{0x0a}),
      TransposeTestCase::MultiLevel({3, 11, 130}, {1, 0, 2}, {{8, 128}, {8, 1}},
                                    {}),
      // Shared small inner dimensions and folded transposed multi-level tiles.
      TransposeTestCase({64, 64, 2}, {1, 0, 2}),
      TransposeTestCase({64, 64, 4}, {1, 0, 2}),
      TransposeTestCase({3, 64, 2}, {1, 0, 2}),
      TransposeTestCase({16, 2, 16, 4}, {2, 1, 0, 3}),
      TransposeTestCase::MultiLevel({128, 5}, {1, 0}, {}, {{8, 128}, {2, 1}},
                                    {}, uint8_t{0x7f}),
      TransposeTestCase::MultiLevel({5, 128}, {1, 0}, {{8, 128}, {2, 1}}, {}),
      TransposeTestCase::MultiLevel({512, 520}, {1, 0}, {}, {{8, 128}, {2, 1}},
                                    {}, uint8_t{0x7f}),
      TransposeTestCase::MultiLevel({520, 512}, {1, 0}, {{8, 128}, {2, 1}}, {}),
      TransposeTestCase::MultiLevel({515, 513}, {1, 0}, {}, {{8, 128}, {2, 1}},
                                    {}, uint8_t{0x3c}),
      TransposeTestCase::MultiLevel({513, 515}, {1, 0}, {{8, 128}, {2, 1}}, {}),
      TransposeTestCase::MultiLevel({2, 256, 512}, {2, 0, 1}, {},
                                    {{8, 128}, {2, 1}}, {}, uint8_t{0x5a}),
      // Two-stage 3D interleave/deinterleave (untiled, folded, partial-k, RGB).
      TransposeTestCase({2, 33, 35}, {2, 1, 0}),
      TransposeTestCase({35, 33, 2}, {2, 1, 0}),
      TransposeTestCase({4, 65, 63}, {2, 1, 0}),
      TransposeTestCase({63, 65, 4}, {2, 1, 0}),
      TransposeTestCase({2, 33, 35, 2}, {2, 1, 0, 3}),
      TransposeTestCase({35, 33, 2, 2}, {2, 1, 0, 3}),
      TransposeTestCase({16, 16, 3}, {2, 1, 0}, {}, {}, {64, 4, 1}),
      TransposeTestCase({93, 20}, {1, 0}, {}, {2}, {}, 0x6e),
      TransposeTestCase({20, 93}, {1, 0}, {2}),
      // 2D/4D tiled F64/C128 layouts (same-order & transposed).
      TransposeTestCase({19, 131, 2, 2}, {2, 3, 0, 1}, {}, {8, 128}, {}, 0x5a),
      TransposeTestCase({19, 131, 2, 2}, {2, 3, 1, 0}, {}, {8, 128}, {}, 0x5a),
      TransposeTestCase({2, 2, 19, 131}, {2, 3, 0, 1}, {8, 128}),
      TransposeTestCase({2, 2, 131, 19}, {3, 2, 0, 1}, {8, 128}),
      TransposeTestCase({2, 2}, {0, 1}),
      TransposeTestCase({4, 64, 3}, {2, 1, 0}),
      TransposeTestCase({3, 64, 4}, {2, 1, 0})};
  // Rotated 3D multi-level packed H2D (`{2, 0, 1}`) and D2H (`{1, 2, 0}`),
  // covering partial `k`, unpadded partial tiles, 1..4-bit packings, and RGB.
  struct Rotated3D {
    int64_t m, n, a, t0, t1, k;
    std::optional<uint8_t> pad;
  };
  static constexpr Rotated3D kRotated3D[] = {
      {9, 131, 17, 8, 128, 2, 0xff},        {3, 16, 16, 4, 128, 2, 0x5a},
      {3, 16, 16, 8, 128, 2, 0x5a},         {1, 16, 16, 4, 128, 4, 0x5a},
      {2, 16, 16, 4, 128, 4, 0x5a},         {3, 16, 16, 4, 16, 4, 0x5a},
      {3, 131, 17, 8, 128, 4, 0x5a},        {3, 9, 17, 8, 128, 4, std::nullopt},
      {3, 131, 17, 8, 128, 8, 0x0a},        {5, 16, 16, 8, 128, 8, 0x0a},
      {7, 9, 17, 8, 128, 8, std::nullopt},  {3, 131, 9, 16, 128, 16, 0x03},
      {3, 131, 9, 32, 128, 32, 0x01},       {13, 66, 3, 8, 128, 2, 0xff},
      {13, 66, 3, 8, 128, 4, std::nullopt}, {3, 16, 3, 4, 16, 4, 0x5a},
      {13, 66, 3, 8, 128, 8, 0x0a}};
  for (const Rotated3D& r : kRotated3D) {
    cases.push_back(TransposeTestCase::MultiLevel(
        {r.m, r.n, r.a}, {2, 0, 1}, {}, {{r.t0, r.t1}, {r.k, 1}}, {}, r.pad));
    cases.push_back(TransposeTestCase::MultiLevel(
        {r.a, r.m, r.n}, {1, 2, 0}, {{r.t0, r.t1}, {r.k, 1}}, {}));
  }
  // Native 1D multi-level packed `T(T0)...(L)(pf, 1)` (exact, sub-lane, ragged
  // multi-row, multi-tile, odd-lane, 2-level, 4-level, strided, and unpadded).
  struct PackedR1 {
    int64_t n;
    int64_t outer0 = 0;
    int64_t outer1 = 0;
    int64_t lanes;
    int64_t pf;
    std::optional<int64_t> stride = std::nullopt;
    std::optional<uint8_t> pad = uint8_t{0xff};
  };
  static constexpr PackedR1 kPackedR1[] = {
      {5, 1024, 0, 128, 2},                                // sub-lane, pf=2
      {200, 256, 0, 128, 2},                               // ragged 1-tile
      {200, 1024, 0, 128, 2, 48},                          // positive stride
      {200, 1024, 0, 128, 2, -48},                         // negative stride
      {200, 1024, 0, 128, 2, 0},                           // zero stride
      {4109, 1024, 0, 128, 2},                             // multi-tile ragged
      {44, 1024, 0, 128, 4},                               // sub-lane, pf=4
      {300, 1024, 0, 128, 4, std::nullopt, std::nullopt},  // unpadded
      {1000, 1024, 0, 128, 4},                  // ragged 1-tile, pf=4
      {300, 1024, 0, 128, 1},                   // pf == 1 (unpacked)
      {1, 1024, 0, 128, 8, 48, uint8_t{0x0a}},  // single-elem strided
      {128, 1024, 0, 128, 8, std::nullopt, uint8_t{0x0a}},   // exact lane
      {300, 1024, 0, 128, 8, std::nullopt, uint8_t{0x0a}},   // ragged s4
      {2049, 1024, 0, 128, 8, std::nullopt, uint8_t{0x0a}},  // multi-tile s4
      {10, 18, 0, 3, 3, std::nullopt, uint8_t{0x0a}},  // odd pf (unaligned s4)
      {300, 2048, 0, 128, 16, std::nullopt, uint8_t{0x03}},  // pf=16 (u2)
      {300, 4096, 0, 128, 32, std::nullopt, uint8_t{0x01}},  // pf=32 (u1)
      {17, 12, 0, 3, 2, 48},                           // odd lanes strided
      {53, 48, 0, 3, 8, std::nullopt, uint8_t{0x0a}},  // odd lanes s4
      {300, 0, 0, 128, 4},                             // 2-level (no outer T0)
      {2500, 2048, 1024, 128, 2},                      // 4-level
  };
  for (const PackedR1& r : kPackedR1) {
    std::vector<std::vector<int64_t>> tilings;
    if (r.outer0 > 0) {
      tilings.push_back({r.outer0});
    }
    if (r.outer1 > 0) {
      tilings.push_back({r.outer1});
    }
    tilings.push_back({r.lanes});
    tilings.push_back({r.pf, 1});
    std::vector<int64_t> stride;
    if (r.stride.has_value()) {
      stride.push_back(*r.stride);
    }
    cases.push_back(
        TransposeTestCase::MultiLevel({r.n}, {0}, {}, tilings, stride, r.pad));
    if (stride.empty()) {
      cases.push_back(TransposeTestCase::MultiLevel({r.n}, {0}, tilings, {}));
    }
  }
  // General XLA nested-tiling cases: 3-level inverted splits, 2D with 1D packed
  // minor dim, and left-padded high-rank tiles on 1D and 0D arrays.
  for (const std::vector<std::vector<int64_t>>& t :
       std::vector<std::vector<std::vector<int64_t>>>{
           {{1024}, {128}, {32}, {4, 1, 1}},
           {{1024}, {128}, {32}, {1, 4, 1}},
           {{1024}, {128}, {32}, {4, 2, 1}},
       }) {
    cases.push_back(
        TransposeTestCase::MultiLevel({300}, {0}, {}, t, {}, uint8_t{0xff}));
    cases.push_back(TransposeTestCase::MultiLevel({300}, {0}, t, {}));
  }
  for (int64_t pf : {4, 8}) {
    std::vector<std::vector<int64_t>> t = {{1024}, {128}, {pf, 1}};
    cases.push_back(TransposeTestCase::MultiLevel({5, 300}, {0, 1}, {}, t, {},
                                                  uint8_t{0x0a}));
    cases.push_back(TransposeTestCase::MultiLevel({5, 300}, {0, 1}, t, {}));
    cases.push_back(TransposeTestCase::MultiLevel({300, 5}, {1, 0}, {}, t, {},
                                                  uint8_t{0x0a}));
    cases.push_back(TransposeTestCase::MultiLevel({300, 5}, {1, 0}, t, {}));
  }
  for (int64_t pf : {4, 8}) {
    std::vector<std::vector<int64_t>> t = {{8, 128}, {pf, 1}};
    cases.push_back(
        TransposeTestCase::MultiLevel({300}, {0}, {}, t, {}, uint8_t{0x0a}));
    cases.push_back(TransposeTestCase::MultiLevel({300}, {0}, t, {}));
  }
  for (const std::vector<std::vector<int64_t>>& t :
       std::vector<std::vector<std::vector<int64_t>>>{{{128}},
                                                      {{8, 128}, {2, 1}}}) {
    cases.push_back(
        TransposeTestCase::MultiLevel({}, {}, {}, t, {}, uint8_t{0xff}));
    cases.push_back(TransposeTestCase::MultiLevel({}, {}, t, {}));
  }
  cases.push_back(TransposeTestCase::MultiLevel(
      {4790, 33}, {1, 0}, {{12, 3}, {256, 6, 2, 3}, {1}}, {}));
  return cases;
}

struct RandomTransposeTestCase {
  TransposeTestCase test_case;
  int elem_size;
  int parallelism;
  TransposePlan::Transformation transformation;
  TransposePlan::ChunkContiguity chunk_contiguity;
  bool use_execute_chunk;
  std::optional<int> src_bits_per_element;
  std::optional<int> dest_bits_per_element;
  bool chunk_leading_dim_as_planes;
  int64_t chunk_alignment_bytes;

  RandomTransposeTestCase(TransposeTestCase tc, int es, int p,
                          TransposePlan::Transformation t,
                          TransposePlan::ChunkContiguity c, bool u,
                          std::optional<int> src_bits = std::nullopt,
                          std::optional<int> dst_bits = std::nullopt,
                          bool planes = false, int64_t chunk_align = 1)
      : test_case(std::move(tc)),
        elem_size(es),
        parallelism(p),
        transformation(t),
        chunk_contiguity(c),
        use_execute_chunk(u),
        src_bits_per_element(src_bits),
        dest_bits_per_element(dst_bits),
        chunk_leading_dim_as_planes(planes),
        chunk_alignment_bytes(chunk_align) {}

  std::string ToString() const {
    std::string s = absl::StrFormat(
        "%s,elem_size=%d,threads=%d,transformation=%x,contiguity=%d,chunked=%d",
        test_case.ToString(), elem_size, parallelism,
        static_cast<int>(transformation), static_cast<int>(chunk_contiguity),
        use_execute_chunk);
    if (src_bits_per_element.has_value()) {
      absl::StrAppendFormat(&s, ",src_bits=%d", *src_bits_per_element);
    }
    if (dest_bits_per_element.has_value()) {
      absl::StrAppendFormat(&s, ",dst_bits=%d", *dest_bits_per_element);
    }
    if (chunk_leading_dim_as_planes) {
      absl::StrAppend(&s, ",planes=1");
    }
    if (chunk_alignment_bytes > 1) {
      absl::StrAppendFormat(&s, ",align=%d", chunk_alignment_bytes);
    }
    return s;
  }
};

std::ostream& operator<<(std::ostream& os,
                         const RandomTransposeTestCase& test) {
  os << test.ToString();
  return os;
}

std::vector<RandomTransposeTestCase> GetRandomTransposeTestCases() {
  std::vector<RandomTransposeTestCase> cases;
#if defined(PLATFORM_GOOGLE)
  auto seed_seq = absl::MakeTaggedSeedSeq("RANDOM_TRANSPOSE_SEED",
                                          absl::LogInfoStreamer().stream());
  absl::BitGen bitgen(seed_seq);
#else
  absl::BitGen bitgen;
#endif

  for (int i = 0; i < absl::GetFlag(FLAGS_transpose_num_random_testcases);
       ++i) {
    bool valid = false;
    for (int retry = 0; retry < 10 && !valid; ++retry) {
      // Sample a mix of compact high-rank shapes and lower-rank large shapes
      // (> 256 KiB) that trigger post-chunking cache-blocking splits.
      const bool large_shape = absl::Bernoulli(bitgen, 0.35);
      int rank = large_shape ? absl::Uniform<int>(bitgen, 1, 5)
                             : (absl::Bernoulli(bitgen, 0.05)
                                    ? 0
                                    : absl::Uniform<int>(bitgen, 1, 7));
      // Sample element bit width uniformly across sub-byte (1, 2, 4) and
      // byte-sized (8, 16, 32, 64, 128) types.
      constexpr int kElemBits[] = {1, 2, 4, 8, 16, 32, 64, 128};
      const int elem_bits = kElemBits[absl::Uniform<int>(bitgen, 0, 8)];
      int elem_size = std::max(1, elem_bits / 8);
      std::optional<int> src_bits;
      std::optional<int> dst_bits;
      auto transformation = TransposePlan::Transformation::kNone;
      if (elem_bits < 8) {
        if (absl::Bernoulli(bitgen, 0.5)) {
          dst_bits = elem_bits;
        } else {
          src_bits = elem_bits;
        }
      } else if (rank >= 1 && elem_bits == 32 &&
                 absl::Bernoulli(bitgen, 0.35)) {
        transformation = absl::Bernoulli(bitgen, 0.5)
                             ? TransposePlan::Transformation::kF64ToEf57
                             : TransposePlan::Transformation::kEf57ToF64;
      }

      // Cap large-shape mode at 8 MiB so reference execution stays fast under
      // sanitizers while still exercising multi-block cache splits.
      int64_t max_bytes = large_shape ? (8LL << 20) : (100LL << 20);
      int64_t max_elems = max_bytes / elem_size;
      std::vector<int64_t> dims(rank);
      int big_dim = large_shape ? absl::Uniform<int>(bitgen, 0, rank) : -1;
      int64_t total_elems = 1;
      for (int j = 0; j < rank; ++j) {
        if (j == big_dim) {
          dims[j] = absl::Uniform<int>(bitgen, 256, 16385);
        } else {
          dims[j] = absl::Uniform<int>(bitgen, 1, large_shape ? 130 : 100);
        }
        if (total_elems * dims[j] > max_elems) {
          dims[j] = 1;
        }
        total_elems *= dims[j];
      }

      std::vector<int64_t> permutation(rank);
      std::iota(permutation.begin(), permutation.end(), 0);
      // For packed types, keep the minormost dimension matching half the time
      // so randomized testing regularly hits the sublane
      // interleave/deinterleave kernels alongside general transposed layouts.
      if (elem_bits < 32 && rank >= 2 && absl::Bernoulli(bitgen, 0.5)) {
        auto prefix = absl::MakeSpan(permutation).first(rank - 1);
        absl::c_shuffle(prefix, bitgen);
      } else if (!large_shape || !absl::Bernoulli(bitgen, 0.25)) {
        absl::c_shuffle(permutation, bitgen);
      }

      std::vector<std::vector<int64_t>> input_tilings;
      std::vector<std::vector<int64_t>> output_tilings;
      auto sample_tilings = [&](std::vector<std::vector<int64_t>>& levels,
                                absl::Span<const int64_t> side_dims) {
        // Fuzz the general XLA `apply_tile` grammar: 1..4 levels, arbitrary
        // trailing rank `k` (including left-padded synthetic dims and
        // multi-level inverted chains like `T(T0)(L)(S)(p, q, 1)`), and
        // non-power-of-2 divisors.
        if (rank == 0 || absl::Bernoulli(bitgen, 0.45)) {
          static constexpr int64_t kOuterSizes[] = {
              1,  2,  3,  4,  6,   8,   12,  16,  24,
              32, 48, 64, 96, 128, 192, 256, 384, 512};
          struct CurAxis {
            int64_t ext;
            bool is_inner;
          };
          std::vector<CurAxis> cur;
          cur.reserve(side_dims.size() + 4);
          for (int64_t d : side_dims) {
            cur.push_back({d, false});
          }
          const int num_levels = absl::Uniform<int>(bitgen, 1, 5);
          for (int l = 0; l < num_levels; ++l) {
            const int max_k =
                std::min<int>(4, static_cast<int>(cur.size()) + 1);
            const int k =
                (l == 0 && !cur.empty() && absl::Bernoulli(bitgen, 0.5))
                    ? 1
                    : absl::Uniform<int>(bitgen, 1, max_k + 1);
            while (static_cast<int>(cur.size()) < k) {
              cur.insert(cur.begin(), {1, false});
            }
            const size_t base = cur.size() - k;
            std::vector<CurAxis> old(cur.begin() + base, cur.end());
            cur.resize(base);
            std::vector<int64_t> tile(k);
            for (int j = 0; j < k; ++j) {
              if (old[j].is_inner) {
                std::vector<int64_t> divs;
                for (int64_t d = 1; d <= old[j].ext; ++d) {
                  if (old[j].ext % d == 0) {
                    divs.push_back(d);
                  }
                }
                tile[j] = divs[absl::Uniform<size_t>(bitgen, 0, divs.size())];
              } else {
                const size_t n_sizes =
                    (large_shape && cur.size() <= 2) ? 18 : 10;
                tile[j] =
                    kOuterSizes[absl::Uniform<size_t>(bitgen, 0, n_sizes)];
              }
              cur.push_back(
                  {CeilOfRatio(old[j].ext, tile[j]), old[j].is_inner});
            }
            for (int j = 0; j < k; ++j) {
              cur.push_back({tile[j], true});
            }
            levels.push_back(std::move(tile));
          }
          return;
        }
        // For 1D arrays, occasionally sample 1D packed `T(T0)(L)(pf, 1)` or
        // left-padded 2D `T(R, L)(pf, 1)`.
        if (rank == 1 && elem_bits < 32 && absl::Bernoulli(bitgen, 0.5)) {
          const int64_t pack_k = 32 / elem_bits;
          const int64_t lanes = 1 << absl::Uniform<int>(bitgen, 2, 8);
          if (absl::Bernoulli(bitgen, 0.35)) {
            levels.push_back(
                {pack_k * absl::Uniform<int>(bitgen, 1, 3), lanes});
          } else {
            levels.push_back(
                {pack_k * lanes * absl::Uniform<int>(bitgen, 1, 3)});
            levels.push_back({lanes});
          }
          levels.push_back({pack_k, 1});
          return;
        }
        // Half the time for packed types (< 32 bits), sample a 2-level
        // TPU-style `{T0, T1}`, `{32 / elem_bits, 1}` sub-tile.
        if (rank >= 2 && elem_bits < 32 && absl::Bernoulli(bitgen, 0.5)) {
          const int64_t pack_k = 32 / elem_bits;
          const int64_t outer_rows = pack_k * absl::Uniform<int>(bitgen, 1, 5);
          const int64_t lane_tile =
              large_shape ? 128 : (1 << absl::Uniform<int>(bitgen, 4, 8));
          levels.push_back({outer_rows, lane_tile});
          levels.push_back({pack_k, 1});
          return;
        }
        int num_tiled = absl::Uniform<int>(bitgen, 1, std::min(rank, 3) + 1);
        std::vector<int64_t> outer(num_tiled);
        for (int j = 0; j < num_tiled; ++j) {
          if (large_shape && absl::Bernoulli(bitgen, 0.5)) {
            outer[j] = 1 << absl::Uniform<int>(bitgen, 0, 8);  // 1..128
          } else {
            outer[j] = absl::Uniform<int>(bitgen, 1, large_shape ? 129 : 17);
          }
        }
        levels.push_back(std::move(outer));
        int extra_levels = absl::Bernoulli(bitgen, 0.35)
                               ? absl::Uniform<int>(bitgen, 1, 3)
                               : 0;
        for (int l = 0; l < extra_levels; ++l) {
          std::vector<int64_t> sub(num_tiled, 1);
          for (int j = 0; j < num_tiled; ++j) {
            int64_t parent = levels.back()[j];
            std::vector<int64_t> divisors;
            for (int64_t d = 1; d <= parent; ++d) {
              if (parent % d == 0) {
                divisors.push_back(d);
              }
            }
            sub[j] =
                divisors[absl::Uniform<size_t>(bitgen, 0, divisors.size())];
          }
          levels.push_back(std::move(sub));
        }
      };
      // When packing or unpacking sub-byte values, bias toward tiling the
      // packed side (50%) while still covering untiled and opposite-side-tiled
      // layouts.
      int tiling_mode;
      if (dst_bits.has_value()) {
        tiling_mode =
            absl::Bernoulli(bitgen, 0.5) ? 2 : absl::Uniform<int>(bitgen, 0, 2);
      } else if (src_bits.has_value()) {
        tiling_mode = absl::Bernoulli(bitgen, 0.5)
                          ? 1
                          : (absl::Bernoulli(bitgen, 0.5) ? 0 : 2);
      } else {
        tiling_mode = absl::Uniform<int>(bitgen, 0, 3);
      }
      std::vector<int64_t> output_dims = Permute(dims, permutation);
      if (tiling_mode == 1) {
        sample_tilings(input_tilings, dims);
      } else if (tiling_mode == 2) {
        sample_tilings(output_tilings, output_dims);
      }
      // Occasionally snap tiled dimensions to an exact multiple of their outer
      // tile size so coalesced tile-exterior + tile-interior loops are tested
      // alongside partial sibling dimensions.
      auto maybe_snap_to_tile =
          [&](const std::vector<std::vector<int64_t>>& levels, bool is_output) {
            if (levels.empty()) {
              return;
            }
            const auto& outer = levels[0];
            const int offset = rank - static_cast<int>(outer.size());
            for (int j = 0; j < static_cast<int>(outer.size()); ++j) {
              if (offset + j < 0) {
                continue;
              }
              if (outer[j] > 1 && absl::Bernoulli(bitgen, 0.3)) {
                const int d =
                    is_output ? permutation[offset + j] : (offset + j);
                dims[d] = CeilOfRatio(dims[d], outer[j]) * outer[j];
              }
            }
          };
      maybe_snap_to_tile(input_tilings, /*is_output=*/false);
      maybe_snap_to_tile(output_tilings, /*is_output=*/true);

      const bool is_ef57 =
          transformation != TransposePlan::Transformation::kNone;
      const bool to_f64 =
          transformation == TransposePlan::Transformation::kEf57ToF64;
      if (is_ef57) {
        const int paired_dim = to_f64 ? permutation.back() : (rank - 1);
        dims[paired_dim] = RoundUpTo<int64_t>(dims[paired_dim], 2);
        (to_f64 ? output_tilings : input_tilings).clear();
        auto& other_side = to_f64 ? input_tilings : output_tilings;
        const int other_dim =
            to_f64 ? paired_dim : InversePermutation(permutation)[paired_dim];
        if (!other_side.empty()) {
          const std::vector<ExpandedAxis> axes =
              ExpandTiling(to_f64 ? dims : Permute(dims, permutation),
                           other_side, sizeof(float));
          bool odd_or_deep = false;
          int trailing_after_u1 = 0;
          bool saw_u1 = false;
          for (const ExpandedAxis& a : axes) {
            if (a.is_inner && a.extent > 1) {
              if (a.dim == other_dim) {
                odd_or_deep |= (a.unit_size * a.extent) % 2 != 0;
              }
              if (a.dim == other_dim && a.unit_size == 1) {
                saw_u1 = true;
              } else if (saw_u1) {
                ++trailing_after_u1;
              }
            }
          }
          if (odd_or_deep || trailing_after_u1 >= 2) {
            other_side.clear();
          }
        }
      }

      std::vector<int64_t> striding;
      if (!src_bits.has_value() && (!is_ef57 || input_tilings.empty()) &&
          absl::Bernoulli(bitgen, 0.2)) {
        striding.resize(rank);
        for (int j = 0; j < rank; ++j) {
          int r = absl::Uniform<int>(bitgen, -2, 3);
          if (r == 0) {
            striding[j] = 0;
          } else if (r < 0) {
            striding[j] = -static_cast<int64_t>(elem_size) *
                          absl::Uniform<int>(bitgen, 1, 10);
          } else {
            striding[j] = static_cast<int64_t>(elem_size) *
                          absl::Uniform<int>(bitgen, 1, 1000);
          }
        }
        if (is_ef57) {
          const int p = to_f64 ? permutation.back() : (rank - 1);
          int64_t acc = sizeof(float);
          for (int j = rank - 1; j >= 0; --j) {
            const bool unit = (j == rank - 1 && !to_f64);
            const int m = unit ? 2 : absl::Uniform<int>(bitgen, 0, 4);
            striding[j] =
                (j != p && m == 0) ? 0
                : (j != p && m == 1)
                    ? -acc
                    : (unit ? 4 : acc + absl::Uniform<int>(bitgen, 0, 3) * 4);
            acc = std::max<int64_t>(acc, std::abs(striding[j]) * dims[j]);
          }
        }
      }

      // Check input/output sizes with tiling and striding.
      if (SizeOfTiledArray(dims, input_tilings, striding, elem_size) >
          max_bytes) {
        continue;
      }

      output_dims = Permute(dims, permutation);
      if (SizeOfTiledArray(output_dims, output_tilings, elem_size) >
          max_bytes) {
        continue;
      }

      int parallelism = absl::Uniform<int>(bitgen, 1, 17);
      auto chunk_contiguity = static_cast<TransposePlan::ChunkContiguity>(
          absl::Uniform<int>(bitgen, 0, 3));
      bool use_execute_chunk = absl::Bernoulli(bitgen, 0.5);
      bool chunk_leading_dim_as_planes = false;
      if (rank >= 1 &&
          chunk_contiguity != TransposePlan::ChunkContiguity::kNone &&
          !src_bits.has_value() && !dst_bits.has_value() &&
          !(chunk_contiguity == TransposePlan::ChunkContiguity::kInput &&
            !striding.empty()) &&
          absl::Bernoulli(bitgen, 0.35)) {
        const bool out_planes =
            chunk_contiguity == TransposePlan::ChunkContiguity::kOutput;
        const int a_dim = out_planes ? static_cast<int>(permutation[0]) : 0;
        const int b_dim =
            out_planes ? 0
                       : static_cast<int>(InversePermutation(permutation)[0]);
        auto is_tiled = [&](absl::Span<const int64_t> shape,
                            const std::vector<std::vector<int64_t>>& tilings,
                            int d) {
          if (tilings.empty()) {
            return false;
          }
          return absl::c_any_of(ExpandTiling(shape, tilings, elem_size),
                                [d](const ExpandedAxis& a) {
                                  return a.dim == d && a.is_inner &&
                                         a.extent > 1;
                                });
        };
        if (!is_tiled(dims, input_tilings, a_dim) &&
            !is_tiled(output_dims, output_tilings, b_dim)) {
          chunk_leading_dim_as_planes = true;
          use_execute_chunk = true;
        }
      }
      std::optional<uint8_t> tile_padding;
      if (absl::Bernoulli(bitgen, 0.5)) {
        tile_padding = absl::Uniform<uint8_t>(bitgen);
      }
      int64_t chunk_alignment_bytes = 1;
      if (chunk_contiguity != TransposePlan::ChunkContiguity::kNone &&
          !(chunk_contiguity == TransposePlan::ChunkContiguity::kInput &&
            !striding.empty()) &&
          absl::Bernoulli(bitgen, 0.35)) {
        static constexpr int64_t kAlignments[] = {16, 32, 64, 512, 1024};
        chunk_alignment_bytes =
            kAlignments[absl::Uniform<int>(bitgen, 0, std::size(kAlignments))];
        use_execute_chunk = true;
      }

      cases.push_back(RandomTransposeTestCase(
          TransposeTestCase::MultiLevel(dims, permutation, input_tilings,
                                        output_tilings, striding, tile_padding),
          elem_size, parallelism, transformation, chunk_contiguity,
          use_execute_chunk, src_bits, dst_bits, chunk_leading_dim_as_planes,
          chunk_alignment_bytes));
      valid = true;
    }
  }
  return cases;
}

template <typename T>
void ExecuteTestWithT(const TransposeTestCase& test, int parallelism,
                      TransposePlan::Transformation transformation,
                      TransposePlan::ChunkContiguity chunk_contiguity,
                      bool use_execute_chunk,
                      std::optional<int> src_bits_per_element = std::nullopt,
                      std::optional<int> dest_bits_per_element = std::nullopt,
                      std::optional<int> expected_parallelism = std::nullopt,
                      bool chunk_leading_dim_as_planes = false,
                      int64_t chunk_alignment_bytes = 1) {
  const std::optional<int> dest_bits = dest_bits_per_element.has_value()
                                           ? dest_bits_per_element
                                           : test.dest_bits_per_element;
  const bool has_src_subbyte = src_bits_per_element.has_value();
  const bool has_dst_subbyte = dest_bits.has_value();
  if constexpr (sizeof(T) != 1) {
    CHECK(!has_src_subbyte && !has_dst_subbyte);
  }
  const int src_elements_per_byte =
      has_src_subbyte ? (8 / *src_bits_per_element) : 1;
  const int dst_elements_per_byte = has_dst_subbyte ? (8 / *dest_bits) : 1;
  tsl::thread::ThreadPool threadpool(tsl::Env::Default(), "Transpose",
                                     std::max(1, parallelism));
  std::vector<int64_t> output_dims = Permute(test.dims, test.permutation);
  TransposePlan::Options options;
  options.elem_size_in_bytes = sizeof(T);
  options.dims = test.dims;
  options.permutation = test.permutation;
  if (!test.input_striding.empty()) {
    options.input_striding = TransposePlan::Striding{test.input_striding};
  }
  for (const auto& t : test.input_tilings) {
    options.input_tiling.push_back(TransposePlan::Tiling{t});
  }
  for (const auto& t : test.output_tilings) {
    options.output_tiling.push_back(TransposePlan::Tiling{t});
  }
  options.transformation = transformation;
  options.src_bits_per_element = src_bits_per_element;
  options.dest_bits_per_element = dest_bits;
  options.num_threads = parallelism;
  options.chunk_contiguity = chunk_contiguity;
  options.chunk_leading_dim_as_planes = chunk_leading_dim_as_planes;
  options.chunk_alignment_bytes = chunk_alignment_bytes;
  options.tile_padding = test.tile_padding;
  TF_ASSERT_OK_AND_ASSIGN(auto plan, TransposePlan::Create(options));
  if (expected_parallelism.has_value()) {
    EXPECT_EQ(plan->Parallelism(), *expected_parallelism);
  }

  const int64_t unpacked_output_bytes =
      SizeOfTiledArray(plan->OutputDims(), test.output_tilings, sizeof(T));
  int64_t output_size = CeilOfRatio<int64_t>(unpacked_output_bytes, sizeof(T));
  const int64_t output_padded_size =
      has_dst_subbyte ? RoundUpTo<int64_t>(output_size, dst_elements_per_byte)
                      : output_size;
  const int64_t raw_output_elems =
      has_dst_subbyte ? (output_padded_size / dst_elements_per_byte)
                      : output_size;
  const int64_t raw_output_bytes =
      has_dst_subbyte ? raw_output_elems : unpacked_output_bytes;
  const uint8_t default_pad = has_dst_subbyte ? uint8_t{0} : uint8_t{0xFF};
  const uint8_t pad_byte = test.tile_padding.value_or(default_pad);
  const uint8_t init_byte = test.tile_padding
                                ? static_cast<uint8_t>(~*test.tile_padding)
                                : default_pad;
  const uint8_t guard_byte = static_cast<uint8_t>(init_byte ^ 0x5A);
  auto check_guard_bytes = [](const char* buf, int64_t len, uint8_t expected) {
    for (int64_t i = 0; i < len; ++i) {
      if (static_cast<uint8_t>(buf[i]) != expected) {
        ADD_FAILURE() << "Guard byte corrupted at offset " << i << ": expected "
                      << static_cast<int>(expected) << ", got "
                      << static_cast<int>(static_cast<uint8_t>(buf[i]));
        return;
      }
    }
  };

  int64_t min_offset_bytes;
  int64_t input_size_bytes =
      SizeOfTiledArray(test.dims, test.input_tilings, test.input_striding,
                       sizeof(T), &min_offset_bytes);
  int64_t input_size = CeilOfRatio<int64_t>(input_size_bytes, sizeof(T));
  int64_t input_padded_size =
      has_src_subbyte ? RoundUpTo<int64_t>(input_size, src_elements_per_byte)
                      : input_size;
  const bool is_f64_to_ef57 =
      transformation == TransposePlan::Transformation::kF64ToEf57;
  const bool is_ef57_to_f64 =
      transformation == TransposePlan::Transformation::kEf57ToF64;
  std::vector<T> input(input_padded_size);
  std::vector<T> ref_input;
  int64_t input_base_offset_bytes = -min_offset_bytes;
  auto walk_pairs = [&](const auto& shape, const auto& tilings,
                        const auto& strides, int64_t base, auto&& fn) {
    std::vector<ExpandedAxis> axes = ExpandTiling(shape, tilings, 4, strides);
    std::vector<int64_t> idx(shape.size(), 0);
    const int64_t n = std::accumulate(shape.begin(), shape.end(), int64_t{1},
                                      std::multiplies<int64_t>());
    for (int64_t e = 0; e < n; e += 2) {
      fn(e / 2, (base + IndexToByteOffset(axes, idx)) / 4);
      for (int d = shape.size() - 1; d >= 0; --d) {
        if ((idx[d] += (d == shape.size() - 1 ? 2 : 1)) < shape[d]) {
          break;
        }
        idx[d] = 0;
      }
    }
  };
  auto ef57_val = [](int64_t i) -> double {
    using L = std::numeric_limits<double>;
    static constexpr double kS[] = {0.0,
                                    -0.0,
                                    1.0,
                                    -1.0,
                                    L::infinity(),
                                    -L::infinity(),
                                    L::quiet_NaN(),
                                    L::denorm_min(),
                                    L::max(),
                                    0x1.ffffffp+127,
                                    2.0 - 0x1p-52};
    return i < 11 ? kS[i] : (static_cast<double>(i % 1024) * 0.37123456 - 17.5);
  };
  if constexpr (sizeof(T) == 4) {
    if (is_f64_to_ef57) {
      ref_input.assign(input_padded_size, 0);
      walk_pairs(test.dims, test.input_tilings, test.input_striding,
                 input_base_offset_bytes, [&](int64_t k, int64_t off) {
                   const double d = ef57_val(k);
                   auto [hi, lo] = SplitF64ToF32(d);
                   std::memcpy(&input[off], &d, 8);
                   std::memcpy(&ref_input[off], &hi, 4);
                   std::memcpy(&ref_input[off + 1], &lo, 4);
                 });
    } else if (is_ef57_to_f64) {
      for (int64_t i = 0; i + 1 < input_padded_size; i += 2) {
        auto [hi, lo] = SplitF64ToF32(ef57_val(i / 2));
        std::memcpy(&input[i], &hi, 4);
        std::memcpy(&input[i + 1], &lo, 4);
      }
    } else {
      FillRandom<T>(absl::MakeSpan(input));
    }
  } else {
    FillRandom<T>(absl::MakeSpan(input));
  }
  std::vector<char> packed_input;
  if constexpr (sizeof(T) == 1) {
    if (has_src_subbyte || has_dst_subbyte) {
      const int subbyte_bits =
          has_src_subbyte ? *src_bits_per_element : *dest_bits;
      const uint8_t mask = (1u << subbyte_bits) - 1u;
      for (T& v : input) {
        v = static_cast<T>(static_cast<uint8_t>(v) & mask);
      }
    }
    if (has_src_subbyte) {
      packed_input.resize(input_padded_size / src_elements_per_byte);
      if (!packed_input.empty()) {
        PackIntN(
            *src_bits_per_element,
            absl::MakeConstSpan(reinterpret_cast<const char*>(input.data()),
                                input_padded_size),
            absl::MakeSpan(packed_input));
      }
    }
  }
  std::vector<T> expected_output(output_padded_size);
  if (output_padded_size > 0) {
    std::memset(expected_output.data(), pad_byte,
                output_padded_size * sizeof(T));
  }

  ReferenceTranspose<T>(test.dims, test.permutation, test.input_tilings,
                        test.input_striding, test.output_tilings,
                        ref_input.empty() ? input : ref_input,
                        absl::MakeSpan(expected_output).first(output_size),
                        input_base_offset_bytes);
  if constexpr (sizeof(T) == 4) {
    if (is_ef57_to_f64) {
      walk_pairs(output_dims, test.output_tilings, absl::Span<const int64_t>{},
                 0, [&](int64_t /*k*/, int64_t off) {
                   float hi;
                   float lo;
                   std::memcpy(&hi, &expected_output[off], sizeof(float));
                   std::memcpy(&lo, &expected_output[off + 1], sizeof(float));
                   const double d =
                       static_cast<double>(hi) + static_cast<double>(lo);
                   std::memcpy(&expected_output[off], &d, sizeof(double));
                 });
    }
  }
  if constexpr (sizeof(T) == 1) {
    if (has_dst_subbyte) {
      std::vector<T> packed_expected(raw_output_elems);
      if (raw_output_elems > 0) {
        PackIntN(*dest_bits,
                 absl::MakeConstSpan(
                     reinterpret_cast<const char*>(expected_output.data()),
                     output_padded_size),
                 absl::MakeSpan(reinterpret_cast<char*>(packed_expected.data()),
                                raw_output_elems));
      }
      expected_output = std::move(packed_expected);
    }
  }

  CHECK_EQ(input_base_offset_bytes % src_elements_per_byte, 0);
  const char* raw_input_data =
      has_src_subbyte ? packed_input.data()
                      : reinterpret_cast<const char*>(input.data());
  const int64_t raw_input_base_offset =
      input_base_offset_bytes / src_elements_per_byte;
  const int64_t raw_input_total =
      has_src_subbyte ? static_cast<int64_t>(packed_input.size())
                      : input_size * static_cast<int64_t>(sizeof(T));

  const int64_t guard_elems =
      std::max<int64_t>(4, CeilOfRatio<int64_t>(64, sizeof(T)));
  const int64_t guard_bytes = guard_elems * static_cast<int64_t>(sizeof(T));
  std::vector<T> guarded_output(raw_output_elems + 2 * guard_elems);
  std::memset(guarded_output.data(), guard_byte,
              guarded_output.size() * sizeof(T));
  char* output_ptr =
      reinterpret_cast<char*>(guarded_output.data() + guard_elems);
  if (raw_output_bytes > 0) {
    std::memset(output_ptr, init_byte, raw_output_bytes);
  }

  if (use_execute_chunk) {
    int num_chunks = plan->Parallelism();
    const int num_planes = plan->NumChunkPlanes();
    const int64_t plane_stride = plan->ChunkPlaneStrideBytes();
    int64_t input_total = raw_input_total;
    int64_t output_total = raw_output_elems * static_cast<int64_t>(sizeof(T));

    // For contiguous buffers, sum of chunk sizes should equal total.
    bool has_non_default_striding = !test.input_striding.empty();
    if (chunk_contiguity == TransposePlan::ChunkContiguity::kInput &&
        !has_non_default_striding) {
      if (chunk_leading_dim_as_planes) {
        EXPECT_EQ(num_planes, test.dims[0]);
        EXPECT_EQ(num_planes * plane_stride, input_total);
      }
      const int64_t expected_total =
          chunk_leading_dim_as_planes ? plane_stride : input_total;
      int64_t sum = 0;
      for (int i = 0; i < num_chunks; ++i) {
        if (chunk_alignment_bytes > 1) {
          EXPECT_EQ(plan->InputChunkOffsetBytes(i) % chunk_alignment_bytes, 0);
          if (i + 1 < num_chunks ||
              expected_total % chunk_alignment_bytes == 0) {
            EXPECT_EQ(plan->InputChunkSizeBytes(i) % chunk_alignment_bytes, 0);
          }
        }
        sum += plan->InputChunkSizeBytes(i);
      }
      EXPECT_EQ(sum, expected_total);
    }
    if (chunk_contiguity == TransposePlan::ChunkContiguity::kOutput) {
      if (chunk_leading_dim_as_planes) {
        EXPECT_EQ(num_planes, output_dims[0]);
        EXPECT_EQ(num_planes * plane_stride, output_total);
      }
      const int64_t expected_total =
          chunk_leading_dim_as_planes ? plane_stride : output_total;
      int64_t sum = 0;
      for (int i = 0; i < num_chunks; ++i) {
        EXPECT_EQ(plan->OutputChunkOffsetBytes(i), sum);
        if (chunk_alignment_bytes > 1) {
          EXPECT_EQ(plan->OutputChunkOffsetBytes(i) % chunk_alignment_bytes, 0);
          if (i + 1 < num_chunks ||
              expected_total % chunk_alignment_bytes == 0) {
            EXPECT_EQ(plan->OutputChunkSizeBytes(i) % chunk_alignment_bytes, 0);
          }
        }
        sum += plan->OutputChunkSizeBytes(i);
      }
      EXPECT_EQ(sum, expected_total);
    }

    int64_t max_input_chunk_bytes = 0;
    int64_t max_output_chunk_bytes = 0;
    constexpr int64_t kChunkGuardBytes = 64;
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
      int64_t input_offset = plan->InputChunkOffsetBytes(chunk);
      int64_t input_bytes = plan->InputChunkSizeBytes(chunk);
      int64_t output_offset = plan->OutputChunkOffsetBytes(chunk);
      int64_t output_bytes = plan->OutputChunkSizeBytes(chunk);
      max_input_chunk_bytes = std::max(max_input_chunk_bytes, input_bytes);
      max_output_chunk_bytes = std::max(max_output_chunk_bytes, output_bytes);

      const bool input_planes =
          chunk_leading_dim_as_planes &&
          chunk_contiguity == TransposePlan::ChunkContiguity::kInput;
      const int in_planes = input_planes ? num_planes : 1;
      std::vector<char> input_temp(in_planes * input_bytes);
      if (input_bytes > 0) {
        for (int p = 0; p < in_planes; ++p) {
          std::memcpy(input_temp.data() + p * input_bytes,
                      raw_input_data + raw_input_base_offset +
                          p * plane_stride + input_offset,
                      input_bytes);
        }
      }

      if (chunk_contiguity == TransposePlan::ChunkContiguity::kOutput) {
        const int out_planes = chunk_leading_dim_as_planes ? num_planes : 1;
        const int64_t slot_bytes = out_planes * output_bytes;
        std::vector<char> output_temp(slot_bytes + 2 * kChunkGuardBytes,
                                      static_cast<char>(guard_byte));
        std::memset(output_temp.data() + kChunkGuardBytes, init_byte,
                    slot_bytes);
        plan->ExecuteChunk(chunk, input_temp.data(),
                           output_temp.data() + kChunkGuardBytes,
                           /*input_is_global=*/false,
                           /*output_is_global=*/false);
        check_guard_bytes(output_temp.data(), kChunkGuardBytes, guard_byte);
        check_guard_bytes(output_temp.data() + kChunkGuardBytes + slot_bytes,
                          kChunkGuardBytes, guard_byte);
        for (int p = 0; p < out_planes; ++p) {
          std::memcpy(output_ptr + p * plane_stride + output_offset,
                      output_temp.data() + kChunkGuardBytes + p * output_bytes,
                      output_bytes);
        }
      } else {
        plan->ExecuteChunk(chunk, input_temp.data(), output_ptr,
                           /*input_is_global=*/false,
                           /*output_is_global=*/true);
      }
    }
    EXPECT_EQ(plan->MaxInputChunkSizeBytes(), max_input_chunk_bytes);
    EXPECT_EQ(plan->MaxOutputChunkSizeBytes(), max_output_chunk_bytes);
  } else {
    plan->Execute(
        raw_input_data + raw_input_base_offset, output_ptr,
        [&](std::function<void()> fn) { threadpool.Schedule(std::move(fn)); });
  }

  check_guard_bytes(reinterpret_cast<const char*>(guarded_output.data()),
                    guard_bytes, guard_byte);
  check_guard_bytes(output_ptr + raw_output_bytes, guard_bytes, guard_byte);
  auto actual_span = absl::MakeConstSpan(guarded_output)
                         .subspan(guard_elems, raw_output_elems);
  if constexpr (sizeof(T) == 4) {
    if (is_f64_to_ef57) {
      for (size_t i = 0; i < actual_span.size(); ++i) {
        if (std::isnan(absl::bit_cast<float>(actual_span[i])) &&
            std::isnan(absl::bit_cast<float>(expected_output[i]))) {
          expected_output[i] = actual_span[i];
        }
      }
    } else if (is_ef57_to_f64) {
      for (size_t i = 0; i + 1 < actual_span.size(); i += 2) {
        double a, b;
        std::memcpy(&a, &actual_span[i], 8);
        std::memcpy(&b, &expected_output[i], 8);
        if (std::isnan(a) && std::isnan(b)) {
          std::memcpy(&expected_output[i], &a, 8);
        }
      }
    }
  }
  EXPECT_EQ(actual_span, absl::MakeConstSpan(expected_output));
}

void ExecuteTest(const TransposeTestCase& test, int elem_size, int parallelism,
                 TransposePlan::Transformation transformation,
                 TransposePlan::ChunkContiguity chunk_contiguity,
                 bool use_execute_chunk,
                 std::optional<int> src_bits_per_element = std::nullopt,
                 std::optional<int> dest_bits_per_element = std::nullopt,
                 bool chunk_leading_dim_as_planes = false,
                 int64_t chunk_alignment_bytes = 1,
                 std::optional<int> expected_parallelism = std::nullopt) {
  switch (elem_size) {
    case 1:
      ExecuteTestWithT<int8_t>(
          test, parallelism, transformation, chunk_contiguity,
          use_execute_chunk, src_bits_per_element, dest_bits_per_element,
          expected_parallelism, chunk_leading_dim_as_planes,
          chunk_alignment_bytes);
      break;
    case 2:
      CHECK(!src_bits_per_element && !dest_bits_per_element);
      ExecuteTestWithT<int16_t>(
          test, parallelism, transformation, chunk_contiguity,
          use_execute_chunk,
          /*src_bits_per_element=*/std::nullopt,
          /*dest_bits_per_element=*/std::nullopt, expected_parallelism,
          chunk_leading_dim_as_planes, chunk_alignment_bytes);
      break;
    case 4:
      CHECK(!src_bits_per_element && !dest_bits_per_element);
      ExecuteTestWithT<int32_t>(
          test, parallelism, transformation, chunk_contiguity,
          use_execute_chunk,
          /*src_bits_per_element=*/std::nullopt,
          /*dest_bits_per_element=*/std::nullopt, expected_parallelism,
          chunk_leading_dim_as_planes, chunk_alignment_bytes);
      break;
    case 8:
      CHECK(!src_bits_per_element && !dest_bits_per_element);
      ExecuteTestWithT<int64_t>(
          test, parallelism, transformation, chunk_contiguity,
          use_execute_chunk,
          /*src_bits_per_element=*/std::nullopt,
          /*dest_bits_per_element=*/std::nullopt, expected_parallelism,
          chunk_leading_dim_as_planes, chunk_alignment_bytes);
      break;
    case 16:
      CHECK(!src_bits_per_element && !dest_bits_per_element);
      ExecuteTestWithT<absl::int128>(
          test, parallelism, transformation, chunk_contiguity,
          use_execute_chunk,
          /*src_bits_per_element=*/std::nullopt,
          /*dest_bits_per_element=*/std::nullopt, expected_parallelism,
          chunk_leading_dim_as_planes, chunk_alignment_bytes);
      break;
    default:
      LOG(FATAL) << "Unsupported elem_size: " << elem_size;
  }
}

class TransposeTest : public ::testing::TestWithParam<TransposeTestCase> {
 protected:
  template <typename T>
  void TestTranspose(int parallelism) {
    if (GetParam().dest_bits_per_element.has_value()) {
      return;
    }
    ExecuteTest(GetParam(), sizeof(T), parallelism,
                TransposePlan::Transformation::kNone,
                TransposePlan::ChunkContiguity::kNone,
                /*use_execute_chunk=*/false);
  }

  void TestSubbyteTranspose(int dest_bits, int parallelism) {
    TransposeTestCase tc = GetParam();
    if (tc.dest_bits_per_element.value_or(dest_bits) != dest_bits) {
      return;
    }
    tc.dest_bits_per_element = dest_bits;
    ExecuteTest(tc, /*elem_size=*/1, parallelism,
                TransposePlan::Transformation::kNone,
                TransposePlan::ChunkContiguity::kNone,
                /*use_execute_chunk=*/false);
  }

  void TestEf57(bool to_f64) {
    const TransposeTestCase& test = GetParam();
    const int ndim = static_cast<int>(test.dims.size());
    if (test.dest_bits_per_element || ndim == 0 ||
        !test.input_striding.empty()) {
      return;
    }
    const int paired_dim = to_f64 ? test.permutation.back() : (ndim - 1);
    const int b_paired_dim =
        to_f64 ? (ndim - 1) : InversePermutation(test.permutation)[paired_dim];
    auto has_invalid_tiling = [&](const auto& tilings, int dim,
                                  bool is_paired_side) {
      return absl::c_any_of(tilings, [&](const auto& tile) {
        const int offset = ndim - static_cast<int>(tile.size());
        return ((is_paired_side || tile.size() >= 3) && !tile.empty() &&
                tile.back() == 1) ||
               (dim >= offset && tile[dim - offset] > 1 &&
                tile[dim - offset] % 2 != 0);
      });
    };
    if (test.dims[paired_dim] % 2 != 0 ||
        has_invalid_tiling(test.input_tilings, paired_dim, !to_f64) ||
        has_invalid_tiling(test.output_tilings, b_paired_dim, to_f64)) {
      return;
    }
    for (int parallelism : {1, 4}) {
      ExecuteTest(test, sizeof(float), parallelism,
                  to_f64 ? TransposePlan::Transformation::kEf57ToF64
                         : TransposePlan::Transformation::kF64ToEf57,
                  TransposePlan::ChunkContiguity::kNone, false);
    }
  }
};

TEST_P(TransposeTest, TransposeInt4) { TestSubbyteTranspose(4, 1); }
TEST_P(TransposeTest, TransposeInt8) { TestTranspose<int8_t>(1); }
TEST_P(TransposeTest, TransposeInt16) { TestTranspose<int16_t>(1); }
TEST_P(TransposeTest, TransposeInt32) { TestTranspose<int32_t>(1); }
TEST_P(TransposeTest, TransposeInt64) { TestTranspose<int64_t>(1); }
TEST_P(TransposeTest, TransposeInt128) { TestTranspose<absl::int128>(1); }

TEST_P(TransposeTest, ParallelTransposeInt4) { TestSubbyteTranspose(4, 16); }
TEST_P(TransposeTest, ParallelTransposeInt8) { TestTranspose<int8_t>(16); }
TEST_P(TransposeTest, ParallelTransposeInt32) { TestTranspose<int32_t>(16); }

TEST_P(TransposeTest, PackSubbyte) {
  const TransposeTestCase& test = GetParam();
  int64_t num_elems = std::accumulate(test.dims.begin(), test.dims.end(),
                                      int64_t{1}, std::multiplies<int64_t>());
  std::initializer_list<int> bit_widths =
      num_elems <= (1 << 20) ? std::initializer_list<int>{1, 2, 4}
                             : std::initializer_list<int>{4};
  for (int bits : bit_widths) {
    if (test.dest_bits_per_element.has_value() &&
        *test.dest_bits_per_element != bits) {
      continue;
    }
    ExecuteTest(test, /*elem_size=*/1, /*parallelism=*/4,
                TransposePlan::Transformation::kNone,
                TransposePlan::ChunkContiguity::kNone,
                /*use_execute_chunk=*/false,
                /*src_bits_per_element=*/std::nullopt,
                /*dest_bits_per_element=*/bits);
  }
}

TEST_P(TransposeTest, UnpackSubbyte) {
  const TransposeTestCase& test = GetParam();
  if (!test.input_striding.empty() || test.dest_bits_per_element.has_value()) {
    return;
  }
  int64_t num_elems = std::accumulate(test.dims.begin(), test.dims.end(),
                                      int64_t{1}, std::multiplies<int64_t>());
  std::initializer_list<int> bit_widths =
      num_elems <= (1 << 20) ? std::initializer_list<int>{1, 2, 4}
                             : std::initializer_list<int>{4};
  for (int bits : bit_widths) {
    ExecuteTest(test, /*elem_size=*/1, /*parallelism=*/4,
                TransposePlan::Transformation::kNone,
                TransposePlan::ChunkContiguity::kNone,
                /*use_execute_chunk=*/false, /*src_bits_per_element=*/bits);
  }
}

TEST_P(TransposeTest, F64ToEf57) { TestEf57(/*to_f64=*/false); }
TEST_P(TransposeTest, Ef57ToF64) { TestEf57(/*to_f64=*/true); }

INSTANTIATE_TEST_SUITE_P(TransposeTestInstance, TransposeTest,
                         ::testing::ValuesIn(GetTransposeTestCases()));

TEST(TransposeTest, NegativeStrides1D) {
  int64_t n = 10;
  std::vector<int32_t> input(n);
  std::vector<int32_t> output(n);
  std::vector<int32_t> expected(n);
  absl::c_iota(input, int32_t{7});
  std::iota(expected.rbegin(), expected.rend(), 7);
  std::vector<int64_t> dims = {n};
  std::vector<int64_t> permutation = {0};
  TransposePlan::Options options;
  options.elem_size_in_bytes = sizeof(int32_t);
  options.dims = dims;
  options.permutation = permutation;
  std::vector<int64_t> strides = {-int64_t{sizeof(int32_t)}};
  options.input_striding = TransposePlan::Striding{strides};
  TF_ASSERT_OK_AND_ASSIGN(auto plan, TransposePlan::Create(options));
  plan->Execute(input.data() + (n - 1), output.data());
  EXPECT_EQ(expected, output);
}

TEST(TransposeTest, NegativeStrides2D) {
  xla::Array<int16_t> input = {
      {1, 2, 3, 4},
      {5, 6, 7, 8},
      {9, 10, 11, 12},
  };
  xla::Array<int16_t> expected = {
      {4, 8, 12},
      {3, 7, 11},
      {2, 6, 10},
      {1, 5, 9},
  };
  xla::Array<int16_t> output({4, 3});
  std::vector<int64_t> dims = {3, 4};
  std::vector<int64_t> permutation = {1, 0};
  TransposePlan::Options options;
  options.elem_size_in_bytes = sizeof(int16_t);
  options.dims = dims;
  options.permutation = permutation;
  std::vector<int64_t> strides = {4 * sizeof(int16_t),
                                  -int64_t{sizeof(int16_t)}};
  options.input_striding = TransposePlan::Striding{strides};
  TF_ASSERT_OK_AND_ASSIGN(auto plan, TransposePlan::Create(options));
  plan->Execute(input.data() + 3, output.data());
  EXPECT_EQ(expected, output);
}

// Test contiguous chunk execution modes: kNone, kInput, kOutput.
// Uses all TransposeTestCases as test inputs to verify chunked execution.
class ChunkedTransposeTest
    : public ::testing::TestWithParam<
          std::tuple<TransposeTestCase, TransposePlan::ChunkContiguity>> {};

TEST_P(ChunkedTransposeTest, ChunkedTranspose) {
  const auto& [test, mode] = GetParam();
  const int elem_size =
      test.dest_bits_per_element.has_value() ? 1 : sizeof(int32_t);
  ExecuteTest(test, elem_size, 4, TransposePlan::Transformation::kNone, mode,
              /*use_execute_chunk=*/true);
}

INSTANTIATE_TEST_SUITE_P(
    ChunkedTransposeTestInstance, ChunkedTransposeTest,
    ::testing::Combine(
        ::testing::ValuesIn(GetTransposeTestCases()),
        ::testing::Values(TransposePlan::ChunkContiguity::kNone,
                          TransposePlan::ChunkContiguity::kInput,
                          TransposePlan::ChunkContiguity::kOutput)));

class RandomTransposeTest
    : public ::testing::TestWithParam<RandomTransposeTestCase> {};

TEST_P(RandomTransposeTest, RandomTranspose) {
  const RandomTransposeTestCase& test = GetParam();
  LOG(INFO) << "Running random test case: " << test;
  ExecuteTest(test.test_case, test.elem_size, test.parallelism,
              test.transformation, test.chunk_contiguity,
              test.use_execute_chunk, test.src_bits_per_element,
              test.dest_bits_per_element, test.chunk_leading_dim_as_planes,
              test.chunk_alignment_bytes);
}

INSTANTIATE_TEST_SUITE_P(RandomTransposeTestInstance, RandomTransposeTest,
                         ::testing::ValuesIn(GetRandomTransposeTestCases()));

TEST(TransposePlanValidationTest, ValidTiling) {
  TransposePlan::Options options;
  options.elem_size_in_bytes = 1;
  std::vector<int64_t> dims = {6, 98, 9};
  options.dims = dims;
  std::vector<int64_t> permutation = {0, 1, 2};
  options.permutation = permutation;
  std::vector<int64_t> output_tiling = {1, 4};
  options.output_tiling = {TransposePlan::Tiling{output_tiling}};
  auto status_or_plan = TransposePlan::Create(options);
  EXPECT_TRUE(status_or_plan.ok());
}

static std::vector<TransposeTestCase> BenchmarkCases() {
  return std::vector<TransposeTestCase>{
      TransposeTestCase(/*dims=*/{256, 256},
                        /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{512, 512},
                        /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{1024, 1024},
                        /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{256, 256, 256},
                        /*permutation=*/{0, 2, 1}),
      TransposeTestCase(/*dims=*/{256, 256, 256},
                        /*permutation=*/{1, 0, 2}),
      TransposeTestCase(/*dims=*/{256, 256, 256},
                        /*permutation=*/{1, 2, 0}),
      TransposeTestCase(/*dims=*/{256, 256, 256},
                        /*permutation=*/{2, 0, 1}),
      TransposeTestCase(/*dims=*/{256, 256, 256},
                        /*permutation=*/{2, 1, 0}),
      TransposeTestCase(/*dims=*/{512, 512, 512},
                        /*permutation=*/{0, 2, 1}),
      TransposeTestCase(/*dims=*/{512, 512, 512},
                        /*permutation=*/{1, 0, 2}),
      TransposeTestCase(/*dims=*/{512, 512, 512},
                        /*permutation=*/{1, 2, 0}),
      TransposeTestCase(/*dims=*/{512, 512, 512},
                        /*permutation=*/{2, 0, 1}),
      TransposeTestCase(/*dims=*/{512, 512, 512},
                        /*permutation=*/{2, 1, 0}),
      TransposeTestCase(/*dims=*/{64, 224, 224, 3},
                        /*permutation=*/{1, 2, 3, 0}),
      TransposeTestCase(/*dims=*/{256, 64, 64, 3},
                        /*permutation=*/{1, 3, 2, 0}),
      TransposeTestCase(/*dims=*/{256, 3},
                        /*permutation=*/{1, 0}),
      TransposeTestCase(/*dims=*/{3, 256, 256},
                        /*permutation=*/{1, 2, 0}),
      TransposeTestCase(/*dims=*/{256, 256, 3},
                        /*permutation=*/{2, 0, 1}),
      // Output tile-padded cases.
      TransposeTestCase(/*dims=*/{4096, 130}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0}),
      TransposeTestCase(/*dims=*/{513, 513}, /*permutation=*/{0, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0}),
      TransposeTestCase(/*dims=*/{513, 513}, /*permutation=*/{1, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0}),
      TransposeTestCase(/*dims=*/{64, 513, 513}, /*permutation=*/{0, 1, 2},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0}),
      TransposeTestCase(/*dims=*/{64, 513, 513}, /*permutation=*/{0, 2, 1},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0}),
      TransposeTestCase(/*dims=*/{64, 130, 130}, /*permutation=*/{1, 2, 0},
                        /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                        /*input_striding=*/{}, /*tile_padding=*/uint8_t{0}),
      // Multi-level tiled cases (exact-multiple and partial trailing strip).
      TransposeTestCase::MultiLevel(
          /*dims=*/{512, 512}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {4, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{513, 512}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {4, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{512, 512}, /*permutation=*/{0, 1},
          /*input_tilings=*/{{8, 128}, {4, 1}}, /*output_tilings=*/{}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{513, 512}, /*permutation=*/{0, 1},
          /*input_tilings=*/{{8, 128}, {4, 1}}, /*output_tilings=*/{}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{513, 512}, /*permutation=*/{0, 1}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {8, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{513, 512}, /*permutation=*/{0, 1},
          /*input_tilings=*/{{8, 128}, {8, 1}}, /*output_tilings=*/{}),
      // 1D multi-level packed cases (exact and ragged).
      TransposeTestCase::MultiLevel(
          /*dims=*/{262144}, /*permutation=*/{0}, /*input_tilings=*/{},
          /*output_tilings=*/{{1024}, {128}, {4, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{262157}, /*permutation=*/{0}, /*input_tilings=*/{},
          /*output_tilings=*/{{1024}, {128}, {4, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{262144}, /*permutation=*/{0},
          /*input_tilings=*/{{1024}, {128}, {4, 1}}, /*output_tilings=*/{}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{262157}, /*permutation=*/{0},
          /*input_tilings=*/{{1024}, {128}, {4, 1}}, /*output_tilings=*/{}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{262157}, /*permutation=*/{0}, /*input_tilings=*/{},
          /*output_tilings=*/{{1024}, {128}, {8, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{262157}, /*permutation=*/{0},
          /*input_tilings=*/{{1024}, {128}, {8, 1}}, /*output_tilings=*/{}),
      // Shared small-inner-dim and transposed multi-level cases.
      TransposeTestCase(/*dims=*/{512, 512, 2}, /*permutation=*/{1, 0, 2}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{512, 513}, /*permutation=*/{1, 0}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {4, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{513, 512}, /*permutation=*/{1, 0},
          /*input_tilings=*/{{8, 128}, {4, 1}}, /*output_tilings=*/{}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{512, 517}, /*permutation=*/{1, 0}, /*input_tilings=*/{},
          /*output_tilings=*/{{8, 128}, {2, 1}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{130, 65536}, /*permutation=*/{1, 0}, /*input_tilings=*/{},
          /*output_tilings=*/{{128}}, /*input_striding=*/{},
          /*tile_padding=*/uint8_t{0}),
      // Two-stage 3D interleave/deinterleave cases.
      TransposeTestCase(/*dims=*/{2, 512, 512}, /*permutation=*/{2, 1, 0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{65, 64, 128}, /*permutation=*/{2, 0, 1},
          /*input_tilings=*/{}, /*output_tilings=*/{{8, 128}, {4, 1}},
          /*input_striding=*/{}, /*tile_padding=*/uint8_t{0}),
      TransposeTestCase::MultiLevel(
          /*dims=*/{128, 65, 64}, /*permutation=*/{1, 2, 0},
          /*input_tilings=*/{{8, 128}, {4, 1}}, /*output_tilings=*/{}),
  };
}

template <typename T>
void BM_Eigen(const TransposeTestCase& bm, int parallelism,
              ::testing::benchmark::State& state) {
  CHECK_EQ(parallelism, 1);
  Array<T> input(bm.dims);
  input.FillIota(0);
  std::vector<int64_t> output_dims = Permute(bm.dims, bm.permutation);
  Array<T> output(output_dims);
  for (auto s : state) {
    TransposeUsingEigen(input.data(), output.data(), bm.dims, output_dims,
                        bm.permutation);
    tsl::testing::DoNotOptimize(output);
  }
}
static void BM_Eigen_uint8(const TransposeTestCase& bm, int parallelism,
                           ::testing::benchmark::State& state) {
  BM_Eigen<uint8_t>(std::move(bm), parallelism, state);
}
static void BM_Eigen_float(const TransposeTestCase& bm, int parallelism,
                           ::testing::benchmark::State& state) {
  BM_Eigen<float>(bm, parallelism, state);
}

void BM_Transpose(const TransposeTestCase& bm, int parallelism,
                  ::testing::benchmark::State& state, int elem_size_in_bytes,
                  std::optional<int> src_bits_per_element = std::nullopt,
                  std::optional<int> dest_bits_per_element = std::nullopt) {
  TransposePlan::Options options;
  options.elem_size_in_bytes = elem_size_in_bytes;
  options.dims = bm.dims;
  options.permutation = bm.permutation;
  for (const auto& t : bm.input_tilings) {
    options.input_tiling.push_back(TransposePlan::Tiling{t});
  }
  for (const auto& t : bm.output_tilings) {
    options.output_tiling.push_back(TransposePlan::Tiling{t});
  }
  options.tile_padding = bm.tile_padding;
  options.src_bits_per_element = src_bits_per_element;
  options.dest_bits_per_element = dest_bits_per_element;
  options.transformation = TransposePlan::Transformation::kNone;
  options.num_threads = parallelism;

  TF_ASSERT_OK_AND_ASSIGN(auto plan, TransposePlan::Create(options));
  const int64_t input_bytes =
      src_bits_per_element.has_value()
          ? CeilOfRatio<int64_t>(plan->InputNumElems(),
                                 8 / *src_bits_per_element)
          : plan->InputNumElems() * elem_size_in_bytes;
  const int64_t output_bytes =
      dest_bits_per_element.has_value()
          ? CeilOfRatio<int64_t>(plan->OutputNumElems(),
                                 8 / *dest_bits_per_element)
          : plan->OutputNumElems() * elem_size_in_bytes;
  std::vector<char> input(input_bytes, 0x5a);
  std::vector<char> output(output_bytes);
  tsl::thread::ThreadPool threadpool(tsl::Env::Default(), "Transpose",
                                     parallelism);
  for (auto s : state) {
    plan->Execute(input.data(), output.data(), [&](std::function<void()> fn) {
      threadpool.Schedule(std::move(fn));
    });
    tsl::testing::DoNotOptimize(output);
  }
}
static void BM_Transpose_uint8(const TransposeTestCase& bm, int parallelism,
                               ::testing::benchmark::State& state) {
  BM_Transpose(bm, parallelism, state, sizeof(uint8_t));
}
static void BM_Transpose_float(const TransposeTestCase& bm, int parallelism,
                               ::testing::benchmark::State& state) {
  BM_Transpose(bm, parallelism, state, sizeof(float));
}
static void BM_Transpose_Pack4(const TransposeTestCase& bm, int parallelism,
                               ::testing::benchmark::State& state) {
  BM_Transpose(bm, parallelism, state, /*elem_size_in_bytes=*/1,
               /*src_bits_per_element=*/std::nullopt,
               /*dest_bits_per_element=*/4);
}
static void BM_Transpose_Unpack4(const TransposeTestCase& bm, int parallelism,
                                 ::testing::benchmark::State& state) {
  BM_Transpose(bm, parallelism, state, /*elem_size_in_bytes=*/1,
               /*src_bits_per_element=*/4);
}

template <bool kToF64, bool kTranspose, int kComponents>
static void BM_Transpose_Ef57(::testing::benchmark::State& state) {
  constexpr int64_t kRows = 512;
  constexpr int64_t kCols = 512;
  const std::array<int64_t, 3> dims =
      kToF64 ? std::array<int64_t, 3>{kComponents, kRows, kCols}
             : std::array<int64_t, 3>{kRows, kCols, kComponents};
  const std::array<int64_t, 3> perm =
      kTranspose ? std::array<int64_t, 3>{2, 1, 0}
                 : (kToF64 ? std::array<int64_t, 3>{1, 2, 0}
                           : std::array<int64_t, 3>{2, 0, 1});
  const std::array<int64_t, 2> tile = {8, 128};
  TransposePlan::Options opts;
  opts.elem_size_in_bytes = sizeof(float);
  opts.dims = dims;
  opts.permutation = perm;
  if constexpr (kToF64) {
    opts.input_tiling = {TransposePlan::Tiling{tile}};
    opts.transformation = TransposePlan::Transformation::kEf57ToF64;
  } else {
    opts.output_tiling = {TransposePlan::Tiling{tile}};
    opts.transformation = TransposePlan::Transformation::kF64ToEf57;
  }
  absl::StatusOr<std::unique_ptr<TransposePlan>> plan =
      TransposePlan::Create(opts);
  if (!plan.ok()) {
    state.SkipWithError(std::string(plan.status().message()));
    return;
  }
  std::vector<float> a((*plan)->InputNumElems(), 1.0f);
  std::vector<float> b((*plan)->OutputNumElems(), 0.0f);
  for (auto s : state) {
    (*plan)->Execute(a.data(), b.data());
    benchmark::DoNotOptimize(b);
  }
}
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, false, false, 2);
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, false, true, 2);
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, false, false, 4);
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, false, true, 4);
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, true, false, 2);
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, true, true, 2);
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, true, false, 4);
BENCHMARK_TEMPLATE(BM_Transpose_Ef57, true, true, 4);

static void* benchmarks = []() {
  using BenchmarkFn =
      void (*)(const TransposeTestCase&, int, testing::benchmark::State&);
  struct Variant {
    std::string name;
    BenchmarkFn fn;
    std::vector<int> threads;
    bool supports_input_tiling;
    bool supports_output_tiling;
  };
  const std::vector<Variant> variants = {
      {"BM_Eigen_uint8",
       BM_Eigen_uint8,
       {1},
       /*supports_input_tiling=*/false,
       /*supports_output_tiling=*/false},
      {"BM_Transpose_uint8",
       BM_Transpose_uint8,
       {1, 4, 8},
       /*supports_input_tiling=*/true,
       /*supports_output_tiling=*/true},
      {"BM_Eigen_float",
       BM_Eigen_float,
       {1},
       /*supports_input_tiling=*/false,
       /*supports_output_tiling=*/false},
      {"BM_Transpose_float",
       BM_Transpose_float,
       {1, 4, 8},
       /*supports_input_tiling=*/true,
       /*supports_output_tiling=*/true},
      {"BM_Transpose_Pack4",
       BM_Transpose_Pack4,
       {1, 4, 8},
       /*supports_input_tiling=*/false,
       /*supports_output_tiling=*/true},
      {"BM_Transpose_Unpack4",
       BM_Transpose_Unpack4,
       {1, 4, 8},
       /*supports_input_tiling=*/true,
       /*supports_output_tiling=*/false},
  };
  auto benchmark_cases = BenchmarkCases();
  for (const auto& benchmark_case : benchmark_cases) {
    for (const Variant& variant : variants) {
      if ((!benchmark_case.input_tilings.empty() &&
           !variant.supports_input_tiling) ||
          (!benchmark_case.output_tilings.empty() &&
           !variant.supports_output_tiling)) {
        continue;
      }
      for (int num_threads : variant.threads) {
        std::string name =
            absl::StrCat(variant.name, "_threads_", num_threads, "_",
                         absl::StrJoin(benchmark_case.dims, "_"), "_perm_",
                         absl::StrJoin(benchmark_case.permutation, "_"));
        if (!benchmark_case.input_tilings.empty()) {
          absl::StrAppend(&name, "_intile");
          for (const auto& t : benchmark_case.input_tilings) {
            absl::StrAppend(&name, "_", absl::StrJoin(t, "_"));
          }
        }
        if (!benchmark_case.output_tilings.empty()) {
          absl::StrAppend(&name, "_tile");
          for (const auto& t : benchmark_case.output_tilings) {
            absl::StrAppend(&name, "_", absl::StrJoin(t, "_"));
          }
          if (benchmark_case.tile_padding.has_value()) {
            absl::StrAppend(&name, "_pad");
          }
        }

        TransposeTestCase testcase = benchmark_case;
        BenchmarkFn fn = variant.fn;
        benchmark::RegisterBenchmark(
            name.c_str(), [fn, num_threads, testcase](benchmark::State& state) {
              fn(testcase, num_threads, state);
            });
      }
    }
  }
  return nullptr;
}();

// Sweeps the size K of a small stride-1 dimension on either side.
static void* small_dim_benchmarks = []() {
  const std::pair<const char*, int> variants[] = {
      {"u8", 1}, {"u16", 2}, {"u32", 4}, {"u64", 8}, {"u128", 16},
  };
  std::vector<std::pair<std::string, TransposeTestCase>> cases;
  for (int64_t k = 2; k <= 16; ++k) {
    cases.push_back({absl::StrCat("K_", k, "_interleave"),
                     TransposeTestCase(/*dims=*/{k, 256, 256},
                                       /*permutation=*/{1, 2, 0})});
    cases.push_back({absl::StrCat("K_", k, "_deinterleave"),
                     TransposeTestCase(/*dims=*/{256, 256, k},
                                       /*permutation=*/{2, 0, 1})});
  }
  // The 2 and 3 dimensions are coalesced into K = 6.
  cases.push_back(
      {"K_2x3_interleave", TransposeTestCase(/*dims=*/{2, 3, 256, 256},
                                             /*permutation=*/{2, 3, 0, 1})});
  cases.push_back(
      {"K_2x3_deinterleave", TransposeTestCase(/*dims=*/{256, 256, 2, 3},
                                               /*permutation=*/{2, 3, 0, 1})});
  // The small W is coalesced with H on the large side.
  cases.push_back({"HWC_256x4x3_deinterleave",
                   TransposeTestCase(/*dims=*/{256, 4, 3},
                                     /*permutation=*/{2, 0, 1})});
  cases.push_back(
      {"CHW_2x256x4_interleave", TransposeTestCase(/*dims=*/{2, 256, 4},
                                                   /*permutation=*/{1, 2, 0})});
  cases.push_back(
      {"CHW_3x256x4_interleave", TransposeTestCase(/*dims=*/{3, 256, 4},
                                                   /*permutation=*/{1, 2, 0})});
  // Uncoalesced short rows (outer loop over 4096 slices).
  cases.push_back({"Short_4096x8x4_deinterleave",
                   TransposeTestCase(/*dims=*/{4096, 8, 4},
                                     /*permutation=*/{0, 2, 1})});
  cases.push_back({"Short_4096x12x3_deinterleave",
                   TransposeTestCase(/*dims=*/{4096, 12, 3},
                                     /*permutation=*/{0, 2, 1})});
  cases.push_back({"Short_4096x24x4_deinterleave",
                   TransposeTestCase(/*dims=*/{4096, 24, 4},
                                     /*permutation=*/{0, 2, 1})});
  for (const auto& [type_name, elem_size] : variants) {
    for (const auto& [suffix, testcase] : cases) {
      const std::string name =
          absl::StrCat("BM_TransposeSmallDim_", type_name, "_", suffix);
      benchmark::RegisterBenchmark(
          name.c_str(), [elem_size = elem_size,
                         testcase = testcase](benchmark::State& state) {
            BM_Transpose(testcase, /*parallelism=*/1, state, elem_size);
          });
    }
  }
  return nullptr;
}();

enum class StrideMode {
  kTight,          // lda = ldb <= 64B (exercises SseSquare / 128-bit kernel)
  kWideSymmetric,  // lda = ldb > 64B (exercises AvxRectangular gather)
  kWideScatter,    // lda < ldb (exercises AvxRectangular scatter)
};

template <typename T, int bs, StrideMode kStrideMode = StrideMode::kTight>
void BM_TransposeMicroKernel(::testing::benchmark::State& state) {
  constexpr int kOuterBs = BenchmarkOuterBlockSize<T, bs>();
  constexpr int64_t kBlockBytes = kOuterBs * bs * sizeof(T);
  constexpr int64_t kWideBytes = std::max<int64_t>(kBlockBytes, 1024) + 64;
  constexpr int64_t kLda =
      kStrideMode == StrideMode::kWideSymmetric ? kWideBytes : kBlockBytes;
  constexpr int64_t kLdb =
      kStrideMode == StrideMode::kTight ? kBlockBytes : kWideBytes;

  ABSL_CACHELINE_ALIGNED std::array<char, kOuterBs * bs * kLda> src = {};
  ABSL_CACHELINE_ALIGNED std::array<char, kOuterBs * bs * kLdb> dst = {};
  const char* a = src.data();
  char* b = dst.data();
  int64_t lda = kLda;
  int64_t ldb = kLdb;
  int outer_bs = kOuterBs;
  const TransposeOp::Fn fn = GetTransposeMacroKernelOp(sizeof(T), bs);
  for (auto _ : state) {
    benchmark::DoNotOptimize(a);
    benchmark::DoNotOptimize(b);
    benchmark::DoNotOptimize(lda);
    benchmark::DoNotOptimize(ldb);
    benchmark::DoNotOptimize(outer_bs);
    TransposeOp op;
    op.count = 1;
    op.lda = lda;
    op.ldb = ldb;
    op.a_elems = static_cast<uint16_t>(outer_bs * bs);
    op.b_elems = static_cast<uint16_t>(outer_bs * bs);
    fn(&op, a, b, /*scratch=*/nullptr);
    benchmark::ClobberMemory();
  }
  state.SetBytesProcessed(state.iterations() * kOuterBs * kOuterBs * bs * bs *
                          sizeof(T));
}

#define BENCHMARK_MICROKERNEL_ALL_STRIDES(T, bs)      \
  BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, T, bs); \
  BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, T, bs,  \
                     StrideMode::kWideSymmetric);     \
  BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, T, bs, StrideMode::kWideScatter)

// 512 bit (64 byte) rows:
BENCHMARK_MICROKERNEL_ALL_STRIDES(int8_t, 64);
BENCHMARK_MICROKERNEL_ALL_STRIDES(int16_t, 32);
BENCHMARK_MICROKERNEL_ALL_STRIDES(float, 16);
BENCHMARK_MICROKERNEL_ALL_STRIDES(int64_t, 8);
BENCHMARK_MICROKERNEL_ALL_STRIDES(absl::uint128, 4);

#undef BENCHMARK_MICROKERNEL_ALL_STRIDES

// 256-bit (32-byte) rows:
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int8_t, 32);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int16_t, 16);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, float, 8);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int64_t, 4);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, absl::uint128, 2);

// 128-bit (16-byte) rows, tight stride (lda <= 64):
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int8_t, 16);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int16_t, 8);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, float, 4);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int64_t, 2);

// 128-bit (16-byte) rows, wide symmetric stride (lda > 64):
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int8_t, 16,
                   StrideMode::kWideSymmetric);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int16_t, 8,
                   StrideMode::kWideSymmetric);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, float, 4,
                   StrideMode::kWideSymmetric);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int64_t, 2,
                   StrideMode::kWideSymmetric);

// 128-bit (16-byte) rows, wide scatter stride (lda < ldb):
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int8_t, 16,
                   StrideMode::kWideScatter);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int16_t, 8,
                   StrideMode::kWideScatter);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, float, 4, StrideMode::kWideScatter);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int64_t, 2,
                   StrideMode::kWideScatter);

// Sub-128-bit (8B, 4B, 2B) rows:
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int8_t, 8);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int16_t, 4);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, float, 2);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int8_t, 4);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int16_t, 2);
BENCHMARK_TEMPLATE(BM_TransposeMicroKernel, int8_t, 2);

// Wide-stride 5-column slice transposed into a `(6, n)(2, 1)` tiling, where
// each row has two folded 4-byte pairs plus one odd 2-byte trailing element.
void BM_Transpose_StridedPartialSubtile(::testing::benchmark::State& state) {
  const int64_t n = state.range(0);
  const int64_t lda = 4096 + 64;
  const int64_t dims[] = {n, 5};
  const int64_t perm[] = {1, 0};
  const int64_t strides[] = {lda, 2};
  const int64_t tile[] = {6, n};
  const int64_t subtile[] = {2, 1};
  TransposePlan::Options options;
  options.elem_size_in_bytes = 2;
  options.dims = dims;
  options.permutation = perm;
  options.input_striding = TransposePlan::Striding{strides};
  options.output_tiling = {TransposePlan::Tiling{tile},
                           TransposePlan::Tiling{subtile}};
  ASSERT_OK_AND_ASSIGN(auto plan, TransposePlan::Create(options));
  std::vector<char> input(n * lda, 0x5a);
  std::vector<char> output(plan->OutputNumElems() * 2, 0);
  for (auto _ : state) {
    plan->Execute(input.data(), output.data());
    benchmark::DoNotOptimize(output.data());
  }
}
BENCHMARK(BM_Transpose_StridedPartialSubtile)->Arg(2048)->Arg(12000);

TEST(TransposeTest, F64ToEf57Execution) {
  TransposePlan::Options options;
  options.elem_size_in_bytes = sizeof(float);
  std::vector<int64_t> dims = {2, 2};
  std::vector<int64_t> permutation = {1, 0};
  options.dims = dims;
  options.permutation = permutation;
  options.transformation = TransposePlan::Transformation::kF64ToEf57;

  TF_ASSERT_OK_AND_ASSIGN(auto plan, TransposePlan::Create(options));

  // Input is 2 doubles (16 bytes)
  std::vector<double> input = {1.2345, 6.7890};
  // Output is 4 floats (16 bytes)
  std::vector<float> output(4, 0.0f);

  plan->Execute(reinterpret_cast<const char*>(input.data()), output.data());

  // Expected output
  std::vector<float> converted(4, 0.0f);
  for (size_t i = 0; i < input.size(); ++i) {
    auto [hi, lo] = SplitF64ToF32(input[i]);
    converted[2 * i] = hi;
    converted[2 * i + 1] = lo;
  }
  std::vector<float> expected_output = {converted[0], converted[2],
                                        converted[1], converted[3]};

  EXPECT_EQ(output, expected_output);

  // Tiled output with tile_padding.
  const std::vector<int64_t> tiled_dims = {5, 3, 2};
  const std::vector<int64_t> tiled_perm = {2, 1, 0};
  const std::vector<int64_t> tiling = {8, 128};
  options.dims = tiled_dims;
  options.permutation = tiled_perm;
  options.output_tiling = {TransposePlan::Tiling{tiling}};
  TF_ASSERT_OK_AND_ASSIGN(auto ref_plan, TransposePlan::Create(options));
  options.tile_padding = uint8_t{0xff};
  TF_ASSERT_OK_AND_ASSIGN(auto pad_plan, TransposePlan::Create(options));
  std::vector<double> tiled_input(15, 1.25);
  std::vector<uint8_t> expected_bytes(
      pad_plan->OutputNumElems() * sizeof(float), 0xff);
  std::vector<uint8_t> actual_bytes(expected_bytes.size(), 0x00);
  ref_plan->Execute(tiled_input.data(), expected_bytes.data());
  pad_plan->Execute(tiled_input.data(), actual_bytes.data());
  EXPECT_EQ(actual_bytes, expected_bytes);
}

TEST(TransposePlanCache, Basics) {
  std::vector<int64_t> dims = {1, 2, 3};
  std::vector<int64_t> permutation_210 = {2, 1, 0};
  std::vector<int64_t> permutation_120 = {1, 2, 0};
  std::vector<int64_t> permutation_012 = {0, 1, 2};
  TransposePlanCache cache(2);
  TransposePlan::Options o;
  o.elem_size_in_bytes = 4;
  o.dims = dims;
  o.permutation = permutation_210;
  TF_ASSERT_OK_AND_ASSIGN(auto p1, cache.GetOrCreate(o));
  TF_ASSERT_OK_AND_ASSIGN(auto p1a, cache.GetOrCreate(o));
  EXPECT_TRUE(p1.get() == p1a.get());
  TransposePlan::Options o2;
  o2.elem_size_in_bytes = 4;
  o2.dims = dims;
  o2.permutation = permutation_120;
  TF_ASSERT_OK_AND_ASSIGN(auto p2, cache.GetOrCreate(o2));
  EXPECT_TRUE(p1.get() != p2.get());
  TransposePlan::Options o3;
  o3.elem_size_in_bytes = 4;
  o3.dims = dims;
  o3.permutation = permutation_012;
  TF_ASSERT_OK_AND_ASSIGN(auto p3, cache.GetOrCreate(o3));
  EXPECT_TRUE(p3.get() != p1.get());
  TF_ASSERT_OK_AND_ASSIGN(auto p1b, cache.GetOrCreate(o));
  EXPECT_TRUE(p1.get() != p1b.get());

  TransposePlanCache contiguity_cache(4);
  TransposePlan::Options o_none = o;
  o_none.chunk_contiguity = TransposePlan::ChunkContiguity::kNone;
  TransposePlan::Options o_input = o;
  o_input.chunk_contiguity = TransposePlan::ChunkContiguity::kInput;
  TransposePlan::Options o_output = o;
  o_output.chunk_contiguity = TransposePlan::ChunkContiguity::kOutput;
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_none,
                       contiguity_cache.GetOrCreate(o_none));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_input,
                       contiguity_cache.GetOrCreate(o_input));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_output,
                       contiguity_cache.GetOrCreate(o_output));
  EXPECT_NE(p_none, p_input);
  EXPECT_NE(p_none, p_output);
  EXPECT_NE(p_input, p_output);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_output_again,
                       contiguity_cache.GetOrCreate(o_output));
  EXPECT_EQ(p_output, p_output_again);

  TransposePlanCache padding_cache(4);
  TransposePlan::Options o_no_pad = o;
  TransposePlan::Options o_pad_zero = o;
  o_pad_zero.tile_padding = uint8_t{0x00};
  TransposePlan::Options o_pad_ff = o;
  o_pad_ff.tile_padding = uint8_t{0xff};
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_no_pad,
                       padding_cache.GetOrCreate(o_no_pad));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_pad_zero,
                       padding_cache.GetOrCreate(o_pad_zero));
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_pad_ff,
                       padding_cache.GetOrCreate(o_pad_ff));
  EXPECT_NE(p_no_pad, p_pad_zero);
  EXPECT_NE(p_no_pad, p_pad_ff);
  EXPECT_NE(p_pad_zero, p_pad_ff);
  ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> p_pad_ff_again,
                       padding_cache.GetOrCreate(o_pad_ff));
  EXPECT_EQ(p_pad_ff, p_pad_ff_again);
}

class ThreadSafeTransposePlanCacheTest : public testing::TestWithParam<int> {};

TEST_P(ThreadSafeTransposePlanCacheTest, ConcurrentGetOrCreate) {
  const int num_shards = GetParam();
  constexpr int kNumThreads = 8;
  constexpr int kIterations = 100;

  // High-capacity cache: concurrent callers racing on misses and subsequent
  // hits for the same keys should converge on identical cached plan instances.
  {
    ThreadSafeTransposePlanCache cache(/*capacity=*/128, num_shards);
    const std::vector<int64_t> dims = {4, 5, 6};
    const std::array<std::array<int64_t, 3>, 4> perms = {
        std::array<int64_t, 3>{2, 1, 0},
        std::array<int64_t, 3>{1, 2, 0},
        std::array<int64_t, 3>{0, 2, 1},
        std::array<int64_t, 3>{2, 0, 1},
    };
    std::vector<std::array<std::shared_ptr<TransposePlan>, 4>> observed(
        kNumThreads);
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.emplace_back(tsl::Env::Default()->StartThread(
          {}, "transpose_cache_hit_worker", [&, t]() {
            for (int iter = 0; iter < kIterations; ++iter) {
              for (int p = 0; p < static_cast<int>(perms.size()); ++p) {
                TransposePlan::Options o;
                o.elem_size_in_bytes = 4;
                o.dims = dims;
                o.permutation = perms[p];
                ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> plan,
                                     cache.GetOrCreate(o));
                if (iter == 0) {
                  observed[t][p] = plan;
                } else {
                  EXPECT_EQ(observed[t][p].get(), plan.get());
                }
              }
            }
          }));
    }
    threads.clear();

    for (int p = 0; p < static_cast<int>(perms.size()); ++p) {
      ASSERT_NE(observed[0][p], nullptr);
      for (int t = 1; t < kNumThreads; ++t) {
        EXPECT_EQ(observed[0][p].get(), observed[t][p].get());
      }
    }
  }

  // Distinct-key misses + small-capacity eviction stress.
  {
    ThreadSafeTransposePlanCache cache(/*capacity=*/std::max(2, num_shards * 2),
                                       num_shards);
    const std::array<int64_t, 3> perm = {2, 1, 0};
    std::vector<std::unique_ptr<tsl::Thread>> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.emplace_back(tsl::Env::Default()->StartThread(
          {}, "transpose_cache_evict_worker", [&, t]() {
            for (int iter = 0; iter < kIterations; ++iter) {
              const std::array<int64_t, 3> dims = {2 + ((t + iter) % 6),
                                                   3 + (iter % 4), 4 + (t % 3)};
              TransposePlan::Options o;
              o.elem_size_in_bytes = 4;
              o.dims = dims;
              o.permutation = perm;
              ASSERT_OK_AND_ASSIGN(std::shared_ptr<TransposePlan> plan,
                                   cache.GetOrCreate(o));
              EXPECT_EQ(plan->ElemSizeInBytes(), 4);
              EXPECT_EQ(plan->InputNumElems(), dims[0] * dims[1] * dims[2]);
            }
          }));
    }
    threads.clear();
  }
}

TEST_P(ThreadSafeTransposePlanCacheTest, ConcurrentGetOrCreateError) {
  const int num_shards = GetParam();
  constexpr int kNumThreads = 8;
  ThreadSafeTransposePlanCache cache(/*capacity=*/16, num_shards);
  const std::vector<int64_t> dims = {4, 5, 6};
  const std::vector<int64_t> invalid_perm = {0, 0, 1};
  std::vector<std::unique_ptr<tsl::Thread>> threads;
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back(tsl::Env::Default()->StartThread(
        {}, "transpose_cache_error_worker", [&]() {
          TransposePlan::Options o;
          o.elem_size_in_bytes = 4;
          o.dims = dims;
          o.permutation = invalid_perm;
          EXPECT_THAT(
              cache.GetOrCreate(o),
              absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
        }));
  }
  threads.clear();
}

INSTANTIATE_TEST_SUITE_P(ShardCounts, ThreadSafeTransposePlanCacheTest,
                         testing::Values(1, 16));

void TestPackIntN(
    int bits_per_element, absl::Span<const int64_t> dims,
    absl::Span<const int64_t> permutation,
    absl::Span<const int64_t> input_tiling = {},
    absl::Span<const int64_t> output_tiling = {},
    absl::Span<const int64_t> input_striding = {}, int num_threads = 1,
    TransposePlan::ChunkContiguity chunk_contiguity =
        TransposePlan::ChunkContiguity::kNone,
    std::optional<int> expected_parallelism = std::nullopt,
    std::optional<uint8_t> tile_padding = std::nullopt) {
  TransposeTestCase tc(
      std::vector<int64_t>(dims.begin(), dims.end()),
      std::vector<int64_t>(permutation.begin(), permutation.end()),
      std::vector<int64_t>(input_tiling.begin(), input_tiling.end()),
      std::vector<int64_t>(output_tiling.begin(), output_tiling.end()),
      std::vector<int64_t>(input_striding.begin(), input_striding.end()),
      tile_padding, bits_per_element);
  ExecuteTestWithT<int8_t>(
      tc, num_threads, TransposePlan::Transformation::kNone, chunk_contiguity,
      /*use_execute_chunk=*/false, /*src_bits_per_element=*/std::nullopt,
      /*dest_bits_per_element=*/std::nullopt, expected_parallelism);
  if (chunk_contiguity == TransposePlan::ChunkContiguity::kOutput) {
    ExecuteTestWithT<int8_t>(
        tc, num_threads, TransposePlan::Transformation::kNone, chunk_contiguity,
        /*use_execute_chunk=*/true, /*src_bits_per_element=*/std::nullopt,
        /*dest_bits_per_element=*/std::nullopt, expected_parallelism);
  }
}

TEST(TransposeTest, PackInt4_2D) {
  TestPackIntN(4, {4, 4}, {1, 0});
  TestPackIntN(4, {4, 4}, {0, 1});
  TestPackIntN(4, {16, 32}, {1, 0});
  // Aligned partial output tiles on both the stride-1 PackIntN path and the
  // microkernel path.
  TestPackIntN(4, /*dims=*/{6, 8}, /*permutation=*/{0, 1},
               /*input_tiling=*/{}, /*output_tiling=*/{4, 4},
               /*input_striding=*/{}, /*num_threads=*/2,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/2);
  TestPackIntN(4, /*dims=*/{6, 8}, /*permutation=*/{1, 0},
               /*input_tiling=*/{}, /*output_tiling=*/{8, 4},
               /*input_striding=*/{}, /*num_threads=*/2,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/2);
  TestPackIntN(4, /*dims=*/{5, 6}, /*permutation=*/{0, 1},
               /*input_tiling=*/{}, /*output_tiling=*/{8, 16},
               /*input_striding=*/{}, /*num_threads=*/4,
               TransposePlan::ChunkContiguity::kOutput, std::nullopt,
               /*tile_padding=*/uint8_t{0x00});
  TestPackIntN(4, /*dims=*/{6, 8}, /*permutation=*/{1, 0},
               /*input_tiling=*/{}, /*output_tiling=*/{8, 4},
               /*input_striding=*/{}, /*num_threads=*/2,
               TransposePlan::ChunkContiguity::kOutput, std::nullopt,
               /*tile_padding=*/uint8_t{0xff});
  TestPackIntN(4, /*dims=*/{6, 8}, /*permutation=*/{1, 0},
               /*input_tiling=*/{}, /*output_tiling=*/{8, 4},
               /*input_striding=*/{}, /*num_threads=*/2,
               TransposePlan::ChunkContiguity::kOutput, std::nullopt,
               /*tile_padding=*/uint8_t{0x0a});
  // Innermost output dimension splits only at byte boundaries (multiples of
  // loop.chunk_step = elements_per_byte on the memcpy path, or macro-block size
  // on the microkernel path).
  TestPackIntN(4, /*dims=*/{1, 6}, /*permutation=*/{0, 1},
               /*input_tiling=*/{}, /*output_tiling=*/{},
               /*input_striding=*/{}, /*num_threads=*/6,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/3);
  TestPackIntN(4, /*dims=*/{4 * kMaxOuterBlockSizeBytes, 1},
               /*permutation=*/{1, 0}, /*input_tiling=*/{},
               /*output_tiling=*/{}, /*input_striding=*/{2, 1},
               /*num_threads=*/8, TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/4);
}

TEST(TransposeTest, PackInt4_3D) {
  TestPackIntN(4, {4, 6, 8}, {2, 0, 1});
  TestPackIntN(4, {8, 12, 16}, {1, 2, 0});
  TestPackIntN(4, {4, 6, 8}, {1, 0, 2}, /*input_tiling=*/{},
               /*output_tiling=*/{}, /*input_striding=*/{}, /*num_threads=*/1,
               TransposePlan::ChunkContiguity::kNone,
               /*expected_parallelism=*/1);
  TestPackIntN(4, {5, 7, 8}, {1, 0, 2}, /*input_tiling=*/{},
               /*output_tiling=*/{3, 4, 8}, /*input_striding=*/{},
               /*num_threads=*/2, TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/2);
  // Tiled TPU layout s4[512, 128]{1,0:T(8,128)(8,1)E(4)} from row-major host
  // buffer: splitting sublane dim 0 by packing factor 8 yields dims = {64, 128,
  // 8} with input_striding = {8 * 128, 1, 128} (microkernel path).
  TestPackIntN(4, /*dims=*/{64, 128, 8}, /*permutation=*/{0, 1, 2},
               /*input_tiling=*/{}, /*output_tiling=*/{1, 128, 8},
               /*input_striding=*/{8 * 128, 1, 128}, /*num_threads=*/4,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/4);
  // Tiled TPU transpose layout s4[1024, 512]{0,1:T(8,128)(8,1)E(4)} from
  // row-major host buffer: splitting minor-most sublane dim 1 by packing factor
  // 8 yields dims = {1024, 64, 8}, input_striding = {512, 8, 1}, permutation =
  // {1, 0, 2}, output_tiling = {1, 128, 8} (Case 2 folds 8 s4s into uint32_t
  // Transpose2D).
  TestPackIntN(4, /*dims=*/{1024, 64, 8}, /*permutation=*/{1, 0, 2},
               /*input_tiling=*/{}, /*output_tiling=*/{1, 128, 8},
               /*input_striding=*/{512, 8, 1}, /*num_threads=*/4,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/4);
}

TEST(TransposeTest, PackInt2_2D) {
  TestPackIntN(2, {4, 4}, {1, 0});
  TestPackIntN(2, {4, 4}, {0, 1});
  TestPackIntN(2, {16, 32}, {1, 0});
}

TEST(TransposeTest, PackInt1_2D) {
  TestPackIntN(1, {8, 8}, {1, 0});
  TestPackIntN(1, {8, 8}, {0, 1});
  TestPackIntN(1, {16, 32}, {1, 0});
}

TEST(TransposeTest, PackInt4_Unaligned) {
  TestPackIntN(4, {5, 5}, {1, 0});
  TestPackIntN(4, {15, 31}, {1, 0});
  // Partial output tiles where OutputNumElems() (18) > num_elems_ (8).
  TestPackIntN(4, {2, 4}, {1, 0}, /*input_tiling=*/{},
               /*output_tiling=*/{3, 3});
  // Output tiling where b_is_tiled_ is true and b_tiling_.back() == 1.
  TestPackIntN(4, {24, 80}, {0, 1}, /*input_tiling=*/{},
               /*output_tiling=*/{15, 1});
  // Input tiling with aligned stride-1 tile size (uses vectorized kPackSubbyte
  // across 2 chunks) and unaligned stride-1 tile size (routes to fallback
  // pack).
  TestPackIntN(4, {12, 7}, {1, 0}, /*input_tiling=*/{2, 4},
               /*output_tiling=*/{}, /*input_striding=*/{}, /*num_threads=*/4,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/2);
  TestPackIntN(4, {12, 7}, {1, 0}, /*input_tiling=*/{3, 4});
  // Non-unit innermost input stride with aligned tiled output uses the
  // microkernel path without dummy-loop contiguity clamping.
  TestPackIntN(4, {2, 8}, {0, 1}, /*input_tiling=*/{}, /*output_tiling=*/{2, 2},
               /*input_striding=*/{16, 2}, /*num_threads=*/2,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/2);
  // Negative input strides and unaligned 1D/2D/tiled outputs (staged as a
  // single chunk via Plan::Pipe).
  TestPackIntN(4, {4, 4}, {0, 1}, /*input_tiling=*/{}, /*output_tiling=*/{},
               /*input_striding=*/{-8, -1});
  TestPackIntN(4, {5, 5}, {1, 0}, /*input_tiling=*/{}, /*output_tiling=*/{},
               /*input_striding=*/{-5, -1});
  TestPackIntN(4, /*dims=*/{1, 5}, /*permutation=*/{0, 1});
  TestPackIntN(4, /*dims=*/{1, 13}, /*permutation=*/{0, 1}, /*input_tiling=*/{},
               /*output_tiling=*/{}, /*input_striding=*/{}, /*num_threads=*/4,
               TransposePlan::ChunkContiguity::kOutput);
  TestPackIntN(4, {15, 31}, {1, 0}, /*input_tiling=*/{}, /*output_tiling=*/{},
               /*input_striding=*/{}, /*num_threads=*/4,
               TransposePlan::ChunkContiguity::kOutput);
  TestPackIntN(4, {9, 128}, {1, 0}, /*input_tiling=*/{}, /*output_tiling=*/{},
               /*input_striding=*/{}, /*num_threads=*/4,
               TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/1);
  TestPackIntN(4, {5, 5}, {0, 1}, /*input_tiling=*/{},
               /*output_tiling=*/{8, 15}, /*input_striding=*/{},
               /*num_threads=*/4, TransposePlan::ChunkContiguity::kOutput,
               std::nullopt, /*tile_padding=*/uint8_t{0x0a});
  // Coalesced identity layout: odd trailing dim, byte-aligned flattened run.
  TestPackIntN(4, /*dims=*/{2, 3}, /*permutation=*/{0, 1});
  TestPackIntN(4, {20, 5}, {0, 1}, /*input_tiling=*/{},
               /*output_tiling=*/{8, 15}, /*input_striding=*/{},
               /*num_threads=*/2, TransposePlan::ChunkContiguity::kOutput,
               /*expected_parallelism=*/1,
               /*tile_padding=*/uint8_t{0x0a});
}

TEST(TransposeTest, PackInt2_Unaligned) {
  TestPackIntN(2, {5, 5}, {1, 0});
  TestPackIntN(2, {15, 31}, {1, 0});
  TestPackIntN(2, {2, 4}, {1, 0}, /*input_tiling=*/{},
               /*output_tiling=*/{3, 3});
  TestPackIntN(2, {24, 80}, {0, 1}, /*input_tiling=*/{},
               /*output_tiling=*/{15, 1});
  TestPackIntN(2, {8, 5}, {1, 0}, /*input_tiling=*/{},
               /*output_tiling=*/{8, 16}, /*input_striding=*/{},
               /*num_threads=*/4, TransposePlan::ChunkContiguity::kOutput,
               std::nullopt, /*tile_padding=*/uint8_t{0x01});
  TestPackIntN(2, /*dims=*/{4, 3}, /*permutation=*/{0, 1});
}

TEST(TransposeTest, PackInt1_Unaligned) {
  TestPackIntN(1, {5, 5}, {1, 0});
  TestPackIntN(1, {15, 31}, {1, 0});
  TestPackIntN(1, {2, 4}, {1, 0}, /*input_tiling=*/{},
               /*output_tiling=*/{3, 3});
  TestPackIntN(1, {24, 80}, {0, 1}, /*input_tiling=*/{},
               /*output_tiling=*/{15, 1});
  TestPackIntN(1, {3, 11}, {1, 0}, /*input_tiling=*/{},
               /*output_tiling=*/{8, 16}, /*input_striding=*/{},
               /*num_threads=*/4, TransposePlan::ChunkContiguity::kNone,
               std::nullopt, /*tile_padding=*/uint8_t{0xff});
  TestPackIntN(1, /*dims=*/{8, 3}, /*permutation=*/{0, 1});
}

TEST(TransposeTest, Sub64MiBContiguousChunking) {
  // 16 MiB tensor: 2048 x 2048 int32s (4 bytes each).
  // Request 8 chunks (2 MiB each). With ChunkContiguity::kOutput or kInput,
  // ChooseParallelizationStrategy should honor num_threads = 8 without
  // clamping to 1 chunk due to the 64 MiB default threshold.
  const std::vector<int64_t> dims = {2048, 2048};
  const std::vector<int64_t> permutation = {1, 0};
  const std::vector<int64_t> tiling = {8, 128};
  const int64_t num_elems = 2048 * 2048;

  std::vector<int32_t> input(num_elems);
  absl::c_iota(input, 1);

  // 1. Test ChunkContiguity::kOutput (H2D pattern: global input, local output).
  TransposePlan::Options h2d_options;
  h2d_options.elem_size_in_bytes = sizeof(int32_t);
  h2d_options.dims = dims;
  h2d_options.permutation = permutation;
  h2d_options.output_tiling = {TransposePlan::Tiling{tiling}};
  h2d_options.num_threads = 8;
  h2d_options.chunk_contiguity = TransposePlan::ChunkContiguity::kOutput;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> h2d_plan,
                       TransposePlan::Create(h2d_options));
  EXPECT_EQ(h2d_plan->Parallelism(), 8);

  std::vector<int32_t> expected_tiled(num_elems, -1);
  h2d_plan->Execute(input.data(), expected_tiled.data());

  std::vector<int32_t> actual_tiled(num_elems, -1);
  for (int i = 0; i < h2d_plan->Parallelism(); ++i) {
    const int64_t chunk_bytes = h2d_plan->OutputChunkSizeBytes(i);
    const int64_t chunk_offset = h2d_plan->OutputChunkOffsetBytes(i);
    std::vector<uint8_t> slot_buf(chunk_bytes, 0);
    h2d_plan->ExecuteChunk(i, input.data(), slot_buf.data(),
                           /*input_is_global=*/true,
                           /*output_is_global=*/false);
    std::memcpy(reinterpret_cast<uint8_t*>(actual_tiled.data()) + chunk_offset,
                slot_buf.data(), chunk_bytes);
  }
  EXPECT_EQ(actual_tiled, expected_tiled);

  // 2. Test ChunkContiguity::kInput (D2H pattern: local input, global output).
  TransposePlan::Options d2h_options;
  d2h_options.elem_size_in_bytes = sizeof(int32_t);
  d2h_options.dims = dims;
  d2h_options.permutation = permutation;
  d2h_options.input_tiling = {TransposePlan::Tiling{tiling}};
  d2h_options.num_threads = 8;
  d2h_options.chunk_contiguity = TransposePlan::ChunkContiguity::kInput;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> d2h_plan,
                       TransposePlan::Create(d2h_options));
  EXPECT_EQ(d2h_plan->Parallelism(), 8);

  std::vector<int32_t> actual_delinearized(num_elems, -1);
  for (int i = 0; i < d2h_plan->Parallelism(); ++i) {
    const int64_t chunk_bytes = d2h_plan->InputChunkSizeBytes(i);
    const int64_t chunk_offset = d2h_plan->InputChunkOffsetBytes(i);
    std::vector<uint8_t> slot_buf(chunk_bytes, 0);
    std::memcpy(
        slot_buf.data(),
        reinterpret_cast<const uint8_t*>(actual_tiled.data()) + chunk_offset,
        chunk_bytes);
    d2h_plan->ExecuteChunk(i, slot_buf.data(), actual_delinearized.data(),
                           /*input_is_global=*/false,
                           /*output_is_global=*/true);
  }
  EXPECT_EQ(actual_delinearized, input);
}

TEST(TransposeTest, MemcpyParallelizationThreshold) {
  // Verify that plans use the 64 MiB (1 << 26) per-thread threshold when
  // ChunkContiguity::kNone, while still honoring num_threads when contiguous
  // chunking is requested.
  const std::vector<int64_t> perm_1d = {0};
  {
    // 16 MiB 1-D contiguous copy: below the 64 MiB threshold -> 1 thread.
    const std::vector<int64_t> dims = {4 * 1024 * 1024};
    TransposePlan::Options options;
    options.elem_size_in_bytes = sizeof(int32_t);
    options.dims = dims;
    options.permutation = perm_1d;
    options.num_threads = 8;
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kNone;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> plan,
                         TransposePlan::Create(options));
    EXPECT_EQ(plan->Parallelism(), 1);
  }
  {
    // 64 MiB 1-D contiguous copy: exact threshold boundary -> 1 thread.
    const std::vector<int64_t> dims = {16 * 1024 * 1024};
    TransposePlan::Options options;
    options.elem_size_in_bytes = sizeof(int32_t);
    options.dims = dims;
    options.permutation = perm_1d;
    options.num_threads = 8;
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kNone;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> plan,
                         TransposePlan::Create(options));
    EXPECT_EQ(plan->Parallelism(), 1);
  }
  {
    // 128 MiB 1-D contiguous copy: above 64 MiB threshold -> 2 threads.
    const std::vector<int64_t> dims = {32 * 1024 * 1024};
    TransposePlan::Options options;
    options.elem_size_in_bytes = sizeof(int32_t);
    options.dims = dims;
    options.permutation = perm_1d;
    options.num_threads = 8;
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kNone;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> plan,
                         TransposePlan::Create(options));
    EXPECT_EQ(plan->Parallelism(), 2);
  }
  {
    // 16 MiB 2-D tiled identity memcpy: kNone clamps to 1 thread, while
    // kOutput still honors num_threads = 8 for chunked pipelined transfers.
    const std::vector<int64_t> dims = {2048, 2048};
    const std::vector<int64_t> perm_2d = {0, 1};
    const std::vector<int64_t> tiling = {8, 128};
    TransposePlan::Options options;
    options.elem_size_in_bytes = sizeof(int32_t);
    options.dims = dims;
    options.permutation = perm_2d;
    options.output_tiling = {TransposePlan::Tiling{tiling}};
    options.num_threads = 8;
    options.chunk_contiguity = TransposePlan::ChunkContiguity::kNone;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> unchunked_plan,
                         TransposePlan::Create(options));
    EXPECT_EQ(unchunked_plan->Parallelism(), 1);

    options.chunk_contiguity = TransposePlan::ChunkContiguity::kOutput;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> chunked_plan,
                         TransposePlan::Create(options));
    EXPECT_EQ(chunked_plan->Parallelism(), 8);
  }
}

bool PlanHasOp(const transpose_internal::FlattenedPlan& plan,
               TransposeOp::Fn fn) {
  CHECK(fn != nullptr);
  for (const auto& ops : plan.chunk_ops) {
    for (const auto& op : ops) {
      if (op.fn == fn) {
        return true;
      }
    }
  }
  return false;
}

bool PlanHasAnyInterleaveOp(const transpose_internal::FlattenedPlan& plan,
                            int elem_bits) {
  for (int k = 2; k <= 32; ++k) {
    if (auto fn = GetInterleaveOp(elem_bits, k);
        fn != nullptr && PlanHasOp(plan, fn)) {
      return true;
    }
    if (auto fn = GetDeinterleaveOp(elem_bits, k);
        fn != nullptr && PlanHasOp(plan, fn)) {
      return true;
    }
  }
  return false;
}

bool PlanHasTranspose2DOp(const transpose_internal::FlattenedPlan& plan,
                          int elem_size) {
  if (PlanHasOp(plan, transpose_internal::GetScalarTranspose2DOp(elem_size))) {
    return true;
  }
  for (int bs = 2; bs <= 64; bs *= 2) {
    if (auto fn = GetTransposeMacroKernelOp(elem_size, bs);
        fn != nullptr && PlanHasOp(plan, fn)) {
      return true;
    }
  }
  return false;
}

TEST(TransposeTest, InterleaveAndDeinterleaveSelection) {
  enum class Kind { kDefault, kInterleave, kDeinterleave };
  struct SelectionCase {
    std::vector<int64_t> dims;
    std::vector<int64_t> permutation;
    size_t elem_size = 4;
    std::vector<int64_t> input_striding;
    std::vector<std::vector<int64_t>> input_tiling;
    std::vector<std::vector<int64_t>> output_tiling;
    Kind expected_kind;
    int expected_k = 0;
    std::optional<uint8_t> tile_padding = std::nullopt;
  };
  const SelectionCase cases[] = {
      {{3, 8}, {1, 0}, 1, {}, {}, {}, Kind::kInterleave, 3},
      {{3, 8}, {1, 0}, 2, {}, {}, {}, Kind::kInterleave, 3},
      {{3, 8}, {1, 0}, 4, {}, {}, {}, Kind::kInterleave, 3},
      {{3, 8}, {1, 0}, 8, {}, {}, {}, Kind::kInterleave, 3},
      {{3, 8}, {1, 0}, 16, {}, {}, {}, Kind::kInterleave, 3},
      {{3, 7}, {1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{8, 3}, {1, 0}, 1, {}, {}, {}, Kind::kDeinterleave, 3},
      {{8, 3}, {1, 0}, 2, {}, {}, {}, Kind::kDeinterleave, 3},
      {{8, 3}, {1, 0}, 4, {}, {}, {}, Kind::kDeinterleave, 3},
      {{8, 3}, {1, 0}, 8, {}, {}, {}, Kind::kDeinterleave, 3},
      {{8, 3}, {1, 0}, 16, {}, {}, {}, Kind::kDefault, 0},
      {{7, 3}, {1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{2, 8}, {1, 0}, 4, {}, {}, {}, Kind::kInterleave, 2},
      {{5, 8}, {1, 0}, 4, {}, {}, {}, Kind::kInterleave, 5},
      {{6, 8}, {1, 0}, 4, {}, {}, {}, Kind::kInterleave, 6},
      {{7, 8}, {1, 0}, 4, {}, {}, {}, Kind::kInterleave, 7},
      {{7, 8}, {1, 0}, 16, {}, {}, {}, Kind::kInterleave, 7},
      {{4, 8}, {1, 0}, 1, {}, {}, {}, Kind::kInterleave, 4},
      {{4, 8}, {1, 0}, 2, {}, {}, {}, Kind::kInterleave, 4},
      {{4, 8}, {1, 0}, 4, {}, {}, {}, Kind::kInterleave, 4},
      {{4, 8}, {1, 0}, 8, {}, {}, {}, Kind::kInterleave, 4},
      {{4, 8}, {1, 0}, 16, {}, {}, {}, Kind::kDefault, 0},
      {{8, 16}, {1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{8, 2}, {1, 0}, 4, {}, {}, {}, Kind::kDeinterleave, 2},
      {{8, 2}, {1, 0}, 16, {}, {}, {}, Kind::kDefault, 0},
      {{8, 5}, {1, 0}, 4, {}, {}, {}, Kind::kDeinterleave, 5},
      {{8, 6}, {1, 0}, 2, {}, {}, {}, Kind::kDeinterleave, 6},
      {{8, 6}, {1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{8, 7}, {1, 0}, 2, {}, {}, {}, Kind::kDeinterleave, 7},
      {{8, 7}, {1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{8, 4}, {1, 0}, 1, {}, {}, {}, Kind::kDeinterleave, 4},
      {{8, 4}, {1, 0}, 2, {}, {}, {}, Kind::kDeinterleave, 4},
      {{8, 4}, {1, 0}, 4, {}, {}, {}, Kind::kDeinterleave, 4},
      {{8, 4}, {1, 0}, 8, {}, {}, {}, Kind::kDeinterleave, 4},
      {{8, 4}, {1, 0}, 16, {}, {}, {}, Kind::kDefault, 0},
      {{8, (int64_t{1} << 32) + 3}, {1, 0}, 1, {}, {}, {}, Kind::kDefault, 0},
      {{16, 8}, {1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{2, 3, 8}, {2, 0, 1}, 4, {}, {}, {}, Kind::kInterleave, 6},
      {{8, 2, 3}, {1, 2, 0}, 2, {}, {}, {}, Kind::kDeinterleave, 6},
      {{2, 2, 8}, {2, 0, 1}, 1, {}, {}, {}, Kind::kInterleave, 4},
      {{2, 2, 8}, {2, 0, 1}, 4, {}, {}, {}, Kind::kInterleave, 4},
      {{2, 2, 8}, {2, 0, 1}, 16, {}, {}, {}, Kind::kDefault, 0},
      {{2, 4, 8}, {2, 0, 1}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{3, 2, 4}, {1, 2, 0}, 4, {}, {}, {}, Kind::kInterleave, 3},
      {{3, 256, 4}, {1, 2, 0}, 4, {}, {}, {}, Kind::kInterleave, 3},
      {{256, 4, 3}, {2, 0, 1}, 4, {}, {}, {}, Kind::kDeinterleave, 3},
      {{3, 4, 16}, {2, 1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{16, 4, 3}, {2, 1, 0}, 4, {}, {}, {}, Kind::kDefault, 0},
      {{3, 8}, {1, 0}, 4, {32, 4}, {}, {}, Kind::kInterleave, 3},
      {{3, 8}, {1, 0}, 4, {-32, 4}, {}, {}, Kind::kInterleave, 3},
      {{8, 3}, {1, 0}, 4, {12, 4}, {}, {}, Kind::kDeinterleave, 3},
      {{2, 8, 3}, {0, 2, 1}, 4, {-128, 12, 4}, {}, {}, Kind::kDeinterleave, 3},
      {{8, 3}, {1, 0}, 4, {32, 4}, {}, {}, Kind::kDefault, 0},
      {{8, 3}, {1, 0}, 4, {-32, 4}, {}, {}, Kind::kDefault, 0},
      {{32, 224, 224, 3},
       {0, 3, 1, 2},
       4,
       {},
       {},
       {{8, 128}},
       Kind::kDeinterleave,
       3},
      {{32, 3, 224, 224},
       {0, 2, 3, 1},
       4,
       {},
       {{8, 128}},
       {},
       Kind::kInterleave,
       3},
      {{6, 8}, {1, 0}, 4, {}, {}, {{3}}, Kind::kInterleave, 6},
      {{8, 6}, {1, 0}, 2, {}, {{3}}, {}, Kind::kDeinterleave, 6},
      {{7, 8}, {1, 0}, 4, {}, {}, {{3}}, Kind::kDefault, 0},
      {{8, 7}, {1, 0}, 4, {}, {{3}}, {}, Kind::kDefault, 0},
      // Partial multi-level tiled edge blocks still select interleave and
      // deinterleave kernels.
      {{5, 70}, {0, 1}, 2, {}, {}, {{8, 128}, {2, 1}}, Kind::kInterleave, 2},
      {{5, 70}, {0, 1}, 2, {}, {{8, 128}, {2, 1}}, {}, Kind::kDeinterleave, 2},
      {{7, 70}, {0, 1}, 1, {}, {}, {{8, 128}, {4, 1}}, Kind::kInterleave, 4},
      {{7, 70}, {0, 1}, 1, {}, {{8, 128}, {4, 1}}, {}, Kind::kDeinterleave, 4},
      {{5, 600}, {0, 1}, 2, {}, {}, {{8, 1024}, {2, 1}}, Kind::kInterleave, 2},
      {{5, 600},
       {0, 1},
       2,
       {},
       {{8, 1024}, {2, 1}},
       {},
       Kind::kDeinterleave,
       2},
      // Single-row partial strip still picks interleave/deinterleave across
      // the 768-element axis instead of a 1-element `memcpy` loop.
      {{1, 768},
       {0, 1},
       2,
       {},
       {},
       {{2, 128}, {2, 1}},
       Kind::kInterleave,
       2,
       uint8_t{0}},
      {{1, 768}, {1, 0}, 2, {}, {{2, 128}, {2, 1}}, {}, Kind::kDeinterleave, 2},
  };
  for (const auto& tc : cases) {
    transpose_internal::PlanOptions o;
    o.elem_size_in_bytes = tc.elem_size;
    o.dims = tc.dims;
    o.permutation = tc.permutation;
    if (!tc.input_striding.empty()) {
      o.input_striding = tc.input_striding;
    }
    for (const auto& t : tc.input_tiling) {
      o.input_tiling.push_back(t);
    }
    for (const auto& t : tc.output_tiling) {
      o.output_tiling.push_back(t);
    }
    o.tile_padding = tc.tile_padding;
    ASSERT_OK_AND_ASSIGN(transpose_internal::FlattenedPlan plan,
                         transpose_internal::BuildTransposePlan(o));
    const int elem_bits = static_cast<int>(tc.elem_size) * 8;
    switch (tc.expected_kind) {
      case Kind::kInterleave:
        EXPECT_TRUE(PlanHasOp(plan, GetInterleaveOp(elem_bits, tc.expected_k)));
        break;
      case Kind::kDeinterleave:
        EXPECT_TRUE(
            PlanHasOp(plan, GetDeinterleaveOp(elem_bits, tc.expected_k)));
        break;
      case Kind::kDefault:
        EXPECT_FALSE(PlanHasAnyInterleaveOp(plan, elem_bits));
        EXPECT_TRUE(PlanHasTranspose2DOp(plan, tc.elem_size));
        break;
    }
  }
}

TEST(TransposeTest, InterleaveAndDeinterleaveAllSizes) {
  for (int e : {1, 2, 4, 8, 16}) {
    std::vector<TransposeTestCase> cases = {
        TransposeTestCase({6, 8}, {1, 0}, {}, /*output_tiling=*/{3}),
        TransposeTestCase({8, 6}, {1, 0}, /*input_tiling=*/{3}),
        TransposeTestCase({3, 2, 4}, {1, 2, 0}),
        TransposeTestCase({16, 4, 3}, {2, 0, 1}),
        TransposeTestCase({3, 16, 4}, {1, 2, 0}),
    };
    for (int64_t h : {1, 3}) {
      for (int64_t w : {8, 9, 37}) {
        for (int64_t k = 2; k <= 16; ++k) {
          cases.push_back(TransposeTestCase({k, h, w}, {1, 2, 0}));
          cases.push_back(TransposeTestCase({h, w, k}, {2, 0, 1}));
        }
        cases.push_back(TransposeTestCase({2, 3, h, w}, {2, 3, 0, 1}));
        cases.push_back(TransposeTestCase({h, w, 2, 3}, {2, 3, 0, 1}));
      }
    }
    for (int64_t k : {2, 5, 7}) {
      cases.push_back(TransposeTestCase({k, 9}, {1, 0}, {}, {},
                                        /*input_striding=*/{-9 * e, e}));
      cases.push_back(TransposeTestCase({9, k}, {1, 0}, {}, {},
                                        /*input_striding=*/{k * e, -e}));
      cases.push_back(TransposeTestCase({k, 37}, {1, 0}, /*input_tiling=*/{8}));
      cases.push_back(
          TransposeTestCase({37, k}, {1, 0}, {}, /*output_tiling=*/{8}));
    }
    for (const TransposeTestCase& test : cases) {
      SCOPED_TRACE(absl::StrCat(test.ToString(), ",elem_size=", e));
      ExecuteTest(test, e, /*parallelism=*/1,
                  TransposePlan::Transformation::kNone,
                  TransposePlan::ChunkContiguity::kNone,
                  /*use_execute_chunk=*/false);
    }
  }
}

TEST(TransposeTest, PartialTilePaddingWithSplitInnerLoop) {
  // Regression test for partial-tile output padding when an inner output loop
  // (smaller `ldb`, no partial tile of its own) is partitioned across chunks.
  for (int64_t cols : {9, 10}) {
    TransposeTestCase tc(/*dims=*/{128, cols}, /*permutation=*/{1, 0},
                         /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                         /*input_striding=*/{},
                         /*tile_padding=*/uint8_t{0xAB});
    for (int threads : {2, 4}) {
      for (auto contiguity : {TransposePlan::ChunkContiguity::kInput,
                              TransposePlan::ChunkContiguity::kOutput}) {
        for (bool use_chunk : {false, true}) {
          SCOPED_TRACE(absl::StrFormat(
              "cols=%d,threads=%d,contiguity=%d,chunk=%d", cols, threads,
              static_cast<int>(contiguity), use_chunk));
          ExecuteTest(tc, /*elem_size=*/4, /*parallelism=*/threads,
                      TransposePlan::Transformation::kNone, contiguity,
                      use_chunk);
        }
      }

      // Also verify `output_is_global=false` against exact
      // `OutputChunkSizeBytes(chunk)` buffers under `ChunkContiguity::kInput`.
      TransposePlan::Options opts;
      opts.elem_size_in_bytes = 4;
      opts.dims = tc.dims;
      opts.permutation = tc.permutation;
      for (const auto& t : tc.output_tilings) {
        opts.output_tiling.push_back(TransposePlan::Tiling{t});
      }
      opts.tile_padding = uint8_t{0xAB};
      opts.num_threads = threads;
      opts.chunk_contiguity = TransposePlan::ChunkContiguity::kInput;
      ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> plan,
                           TransposePlan::Create(opts));
      EXPECT_GT(plan->Parallelism(), 1);
      std::vector<int32_t> input(128 * cols, 7);
      constexpr int64_t kGuard = 64;
      for (int c = 0; c < plan->Parallelism(); ++c) {
        const int64_t out_bytes = plan->OutputChunkSizeBytes(c);
        std::vector<uint8_t> local_out(out_bytes + 2 * kGuard, 0x55);
        plan->ExecuteChunk(c, input.data(), local_out.data() + kGuard,
                           /*input_is_global=*/true,
                           /*output_is_global=*/false);
        for (int64_t i = 0; i < kGuard; ++i) {
          EXPECT_EQ(local_out[i], 0x55);
          EXPECT_EQ(local_out[kGuard + out_bytes + i], 0x55);
        }
      }
    }
  }

  // Sub-byte packing with split inner output loop and partial-tile padding.
  TestPackIntN(/*bits_per_element=*/4, /*dims=*/{128, 10},
               /*permutation=*/{1, 0}, /*input_tiling=*/{},
               /*output_tiling=*/{8, 128}, /*input_striding=*/{},
               /*num_threads=*/4, TransposePlan::ChunkContiguity::kInput,
               /*expected_parallelism=*/2,
               /*tile_padding=*/uint8_t{0xAB});

  // `ChunkContiguity::kNone` above the 64 MiB parallelization threshold where
  // the inner output loop is split across threads.
  TransposeTestCase large_tc(/*dims=*/{128, 262145}, /*permutation=*/{1, 0},
                             /*input_tiling=*/{}, /*output_tiling=*/{8, 128},
                             /*input_striding=*/{},
                             /*tile_padding=*/uint8_t{0xAB});
  ExecuteTest(large_tc, /*elem_size=*/4, /*parallelism=*/8,
              TransposePlan::Transformation::kNone,
              TransposePlan::ChunkContiguity::kNone,
              /*use_execute_chunk=*/false);
}

namespace {

using OpTreeMatcher = std::function<std::optional<size_t>(
    absl::Span<const TransposeOp> ops, size_t offset,
    testing::MatchResultListener* listener)>;

template <typename T>
bool MatchOpField(const char* name, const T& actual,
                  const testing::Matcher<std::type_identity_t<T>>& matcher,
                  size_t offset, testing::MatchResultListener* listener) {
  if (matcher.Matches(actual)) {
    return true;
  }
  if (listener->IsInterested()) {
    *listener << "at op[" << offset << "]." << name << " (actual "
              << testing::PrintToString(actual) << ", expected ";
    matcher.DescribeTo(listener->stream());
    *listener << ")";
  }
  return false;
}

OpTreeMatcher LoopOp(testing::Matcher<int64_t> count,
                     testing::Matcher<int64_t> da, testing::Matcher<int64_t> db,
                     OpTreeMatcher body) {
  return [count = std::move(count), da = std::move(da), db = std::move(db),
          body = std::move(body)](
             absl::Span<const TransposeOp> ops, size_t offset,
             testing::MatchResultListener* listener) -> std::optional<size_t> {
    if (ops.empty()) {
      *listener << "at op[" << offset << "]: expected OpLoop, got end of plan";
      return std::nullopt;
    }
    const TransposeOp& op = ops.front();
    if (!MatchOpField("fn", op.fn, &transpose_internal::OpLoop, offset,
                      listener) ||
        !MatchOpField("count", op.count, count, offset, listener) ||
        !MatchOpField("da", op.da, da, offset, listener) ||
        !MatchOpField("db", op.db, db, offset, listener) ||
        !MatchOpField("lda", op.lda, 0, offset, listener) ||
        !MatchOpField("ldb", op.ldb, 0, offset, listener) ||
        !MatchOpField("a_elems", op.a_elems, 0, offset, listener) ||
        !MatchOpField("b_elems", op.b_elems, 0, offset, listener) ||
        !MatchOpField("right_off", op.right_off, 0, offset, listener)) {
      return std::nullopt;
    }
    std::optional<size_t> body_size =
        body(ops.subspan(1), offset + 1, listener);
    if (!body_size.has_value()) {
      return std::nullopt;
    }
    return 1 + *body_size;
  };
}

OpTreeMatcher Transpose2DOp(
    testing::Matcher<TransposeOp::Fn> fn, testing::Matcher<int64_t> count,
    testing::Matcher<int64_t> da, testing::Matcher<int64_t> db,
    testing::Matcher<int64_t> lda, testing::Matcher<int64_t> ldb,
    testing::Matcher<uint16_t> a_elems, testing::Matcher<uint16_t> b_elems) {
  return [fn = std::move(fn), count = std::move(count), da = std::move(da),
          db = std::move(db), lda = std::move(lda), ldb = std::move(ldb),
          a_elems = std::move(a_elems), b_elems = std::move(b_elems)](
             absl::Span<const TransposeOp> ops, size_t offset,
             testing::MatchResultListener* listener) -> std::optional<size_t> {
    if (ops.empty()) {
      *listener << "at op[" << offset
                << "]: expected Transpose2D, got end of plan";
      return std::nullopt;
    }
    const TransposeOp& op = ops.front();
    if (!MatchOpField("fn", op.fn, fn, offset, listener) ||
        !MatchOpField("count", op.count, count, offset, listener) ||
        !MatchOpField("da", op.da, da, offset, listener) ||
        !MatchOpField("db", op.db, db, offset, listener) ||
        !MatchOpField("lda", op.lda, lda, offset, listener) ||
        !MatchOpField("ldb", op.ldb, ldb, offset, listener) ||
        !MatchOpField("a_elems", op.a_elems, a_elems, offset, listener) ||
        !MatchOpField("b_elems", op.b_elems, b_elems, offset, listener) ||
        !MatchOpField("right_off", op.right_off, 0, offset, listener)) {
      return std::nullopt;
    }
    return size_t{1};
  };
}

MATCHER_P(MatchesPlan, root, "matches flattened TransposeOp tree") {
  absl::Span<const TransposeOp> ops(arg);
  std::optional<size_t> consumed = root(ops, /*offset=*/0, result_listener);
  if (!consumed.has_value()) {
    return false;
  }
  if (*consumed != ops.size()) {
    *result_listener << "consumed " << *consumed << " of " << ops.size()
                     << " ops";
    return false;
  }
  return true;
}

}  // namespace

TEST(TransposeTest, PostChunkingCacheBlockingPlan) {
  // `float[64, 224, 224, 3]` perm `{1, 2, 3, 0}` coalesces the trailing dims
  // into 150,528 columns, then splits them into 147 panels of 1,024 columns
  // (256 KiB of output) interleaved around the 64-row dimension.
  constexpr int64_t kRows = 64;
  constexpr int64_t kCols = 224 * 224 * 3;
  constexpr int64_t kElemBytes = 4;
  constexpr int64_t kRowBytesA = kCols * kElemBytes;
  constexpr int64_t kColBytesB = kRows * kElemBytes;
  constexpr int64_t kBlock = kMaxOuterBlockSizeBytes / kElemBytes;
  const int64_t inner_block = std::min<int64_t>(
      kBlock, GetMaxTransposeInnerBlockSizeBytes(kElemBytes) / kElemBytes);
  constexpr int64_t kPanelCols = (256 * 1024 / (kBlock * kColBytesB)) * kBlock;
  static_assert(kCols % kPanelCols == 0);
  static_assert(kRows % kBlock == 0);

  const int64_t dims[] = {kRows, 224, 224, 3};
  const int64_t perm[] = {1, 2, 3, 0};
  transpose_internal::PlanOptions o;
  o.elem_size_in_bytes = kElemBytes;
  o.dims = dims;
  o.permutation = perm;
  o.num_threads = 1;
  ASSERT_OK_AND_ASSIGN(transpose_internal::FlattenedPlan plan,
                       transpose_internal::BuildTransposePlan(o));
  EXPECT_EQ(plan.scratch_size, 0);
  ASSERT_EQ(plan.chunk_ops.size(), 1);
  EXPECT_THAT(plan.chunk_ops[0],
              MatchesPlan(LoopOp(
                  kCols / kPanelCols, /*da=*/kPanelCols * kElemBytes,
                  /*db=*/kPanelCols * kColBytesB,
                  LoopOp(kRows / kBlock, /*da=*/kBlock * kRowBytesA,
                         /*db=*/kBlock * kElemBytes,
                         Transpose2DOp(
                             GetTransposeMacroKernelOp(kElemBytes, inner_block),
                             /*count=*/kPanelCols / kBlock,
                             /*da=*/kBlock * kElemBytes,
                             /*db=*/kBlock * kColBytesB, /*lda=*/kRowBytesA,
                             /*ldb=*/kColBytesB,
                             /*a_elems=*/static_cast<uint16_t>(kBlock),
                             /*b_elems=*/static_cast<uint16_t>(kBlock))))));
}

TEST(TransposeTest, OpCopy2DFusionEdgeCases) {
  // Exercises `OpCopy2D` across aligned 2D copies (`tail_bytes == 0`), partial
  // tiles with `full_count >= 2` and `full_count == 1`, standalone `Seq`
  // (`n0 == 1`), multi-threaded chunking (`loop.start > 0`), and negative
  // strides.
  const std::vector<std::pair<TransposeTestCase, int>> cases = {
      // Aligned 2D tiled copy (tail_bytes == 0).
      {TransposeTestCase({16, 256}, {0, 1}, /*input_tiling=*/{4, 64},
                         /*output_tiling=*/{}),
       1},
      // Partial tile with full_count >= 2 (289 = 2 * 128 + 33).
      {TransposeTestCase({3, 4, 289}, {0, 1, 2}, /*input_tiling=*/{4, 128},
                         /*output_tiling=*/{}),
       1},
      // Partial tile with full_count == 1 (160 = 1 * 128 + 32).
      {TransposeTestCase({5, 160}, {0, 1}, /*input_tiling=*/{4, 128},
                         /*output_tiling=*/{}),
       1},
      // Standalone Seq (n0 == 1): 1 row of 300 with tile 128 -> 2*128 + 44.
      {TransposeTestCase({1, 300}, {0, 1}, /*input_tiling=*/{1, 128},
                         /*output_tiling=*/{}),
       4},
      // Output tiling with partial tiles and padding.
      {TransposeTestCase({3, 289}, {0, 1}, /*input_tiling=*/{},
                         /*output_tiling=*/{4, 128}, /*input_striding=*/{},
                         /*tile_padding=*/uint8_t{0xCD}),
       1},
  };
  for (const auto& [tc, elem_size] : cases) {
    for (int threads : {1, 4}) {
      SCOPED_TRACE(absl::StrFormat("%s,elem=%d,threads=%d", tc.ToString(),
                                   elem_size, threads));
      ExecuteTest(tc, elem_size, /*parallelism=*/threads,
                  TransposePlan::Transformation::kNone,
                  TransposePlan::ChunkContiguity::kNone,
                  /*use_execute_chunk=*/false);
    }
  }

  // Negative strides with 2D memcpy (exercises `OpCopy2D` with negative
  // `da0` / `da1` without pointer arithmetic past buffer bounds).
  {
    constexpr int64_t kD0 = 5;
    constexpr int64_t kD1 = 7;
    constexpr int64_t kD2 = 16;
    std::vector<int32_t> input(kD0 * kD1 * kD2);
    std::iota(input.begin(), input.end(), 1);
    std::vector<int32_t> output(kD0 * kD1 * kD2, 0);

    const std::array<int64_t, 3> dims = {kD0, kD1, kD2};
    const std::array<int64_t, 3> perm = {0, 1, 2};
    const std::array<int64_t, 3> strides = {
        -kD1 * kD2 * static_cast<int64_t>(sizeof(int32_t)),
        -kD2 * static_cast<int64_t>(sizeof(int32_t)),
        static_cast<int64_t>(sizeof(int32_t)),
    };
    TransposePlan::Options opts;
    opts.elem_size_in_bytes = sizeof(int32_t);
    opts.dims = dims;
    opts.permutation = perm;
    opts.input_striding = TransposePlan::Striding{strides};
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> plan,
                         TransposePlan::Create(opts));
    const int32_t* start =
        input.data() + (kD0 - 1) * kD1 * kD2 + (kD1 - 1) * kD2;
    plan->Execute(start, output.data());
    for (int64_t i = 0; i < kD0; ++i) {
      for (int64_t j = 0; j < kD1; ++j) {
        for (int64_t k = 0; k < kD2; ++k) {
          const int32_t expected =
              input[((kD0 - 1 - i) * kD1 + (kD1 - 1 - j)) * kD2 + k];
          EXPECT_EQ(output[(i * kD1 + j) * kD2 + k], expected);
        }
      }
    }
  }
}

TEST(TransposeTest, F64ToEf57StridedDoubles1SpecialValues) {
  // Exercises `OpConvertF64ToEf57Hwy` `doubles == 1` scalar path inside a
  // fused `OpPipe` loop, matching the layout of `Linearize_F64_3_3_123_120`,
  // with special floating-point values (NaN, +/-Inf, +/-0, subnormals,
  // extreme exponents).
  constexpr int64_t kRows = 27;  // non-multiple of tile size 16 -> partial tile
  constexpr int64_t kCols = 11;
  std::vector<double> input(kRows * kCols);
  const std::array<double, 10> specials = {
      0.0,
      -0.0,
      1.0,
      -1.0,
      3.14159265358979323846,
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::denorm_min(),
      std::numeric_limits<double>::max(),
  };
  for (int64_t i = 0; i < kRows * kCols; ++i) {
    input[i] = (i < static_cast<int64_t>(specials.size()))
                   ? specials[i]
                   : (static_cast<double>(i) * 1.0000001234567 - 50.25);
  }

  // Viewed as [kRows, kCols, 2] of float, transposed to [kCols, kRows, 2] with
  // permutation {2, 1, 0} -> [2, kCols, kRows] so the inner dim of A (size 2)
  // is not adjacent to B's inner dim (kRows) -> `doubles == 1` strided loop.
  const std::array<int64_t, 3> dims = {kRows, kCols, 2};
  const std::array<int64_t, 3> perm = {2, 1, 0};
  TransposePlan::Options opts;
  opts.elem_size_in_bytes = sizeof(float);
  opts.dims = dims;
  opts.permutation = perm;
  opts.transformation = TransposePlan::Transformation::kF64ToEf57;
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> plan,
                       TransposePlan::Create(opts));

  std::vector<float> output(kRows * kCols * 2, -1.0f);
  plan->Execute(input.data(), output.data());

  for (int64_t r = 0; r < kRows; ++r) {
    for (int64_t c = 0; c < kCols; ++c) {
      auto [exp_hi, exp_lo] = SplitF64ToF32(input[r * kCols + c]);
      const float got_hi = output[0 * (kCols * kRows) + c * kRows + r];
      const float got_lo = output[1 * (kCols * kRows) + c * kRows + r];
      EXPECT_EQ(std::memcmp(&got_hi, &exp_hi, sizeof(float)), 0)
          << "hi mismatch at r=" << r << ", c=" << c;
      EXPECT_EQ(std::memcmp(&got_lo, &exp_lo, sizeof(float)), 0)
          << "lo mismatch at r=" << r << ", c=" << c;
    }
  }
}

TEST(TransposeTest, Ef57PlanKernels) {
  const std::array<int64_t, 2> tile = {8, 128};
  struct Case {
    bool to_f64;
    bool xpose;
    int k;
    std::vector<int64_t> dims;
    std::vector<int64_t> perm;
  };
  for (const Case& c : std::initializer_list<Case>{
           {false, false, 2, {29, 135, 2}, {2, 0, 1}},
           {false, true, 2, {29, 135, 2}, {2, 1, 0}},
           {true, false, 2, {2, 29, 135}, {1, 2, 0}},
           {true, true, 2, {2, 135, 29}, {2, 1, 0}},
           {false, false, 4, {19, 131, 2, 2}, {2, 3, 0, 1}},
           {false, true, 4, {19, 131, 2, 2}, {2, 3, 1, 0}},
           {true, false, 4, {2, 2, 19, 131}, {2, 3, 0, 1}},
           {true, true, 4, {2, 2, 131, 19}, {3, 2, 0, 1}},
       }) {
    transpose_internal::PlanOptions po;
    po.elem_size_in_bytes = sizeof(float);
    po.dims = c.dims;
    po.permutation = c.perm;
    po.transformation = c.to_f64
                            ? transpose_internal::Transformation::kEf57ToF64
                            : transpose_internal::Transformation::kF64ToEf57;
    (c.to_f64 ? po.input_tiling : po.output_tiling) = {tile};
    ASSERT_OK_AND_ASSIGN(auto fp, transpose_internal::BuildTransposePlan(po));
    EXPECT_TRUE(PlanHasOp(
        fp, c.to_f64 ? GetInterleaveOp(32, c.k) : GetDeinterleaveOp(32, c.k)));
    EXPECT_TRUE(PlanHasOp(
        fp, c.to_f64 ? GetConvertEf57ToF64Op() : GetConvertF64ToEf57Op()));
    if (c.xpose) {
      EXPECT_TRUE(PlanHasTranspose2DOp(fp, c.k * 4));
    }
  }
}

TEST(TransposeTest, Ef57Validation) {
  struct InvalidCase {
    std::vector<int64_t> dims;
    std::vector<int64_t> perm;
    std::vector<std::vector<int64_t>> in_tiling;
    std::vector<std::vector<int64_t>> out_tiling;
    bool to_f64;
    std::optional<int> dest_bits = std::nullopt;
  };
  for (const InvalidCase& c : std::initializer_list<InvalidCase>{
           {{4, 3}, {0, 1}, {}, {}, true},
           {{4, 8}, {1, 0}, {{3, 8}}, {}, true},
           {{4, 8}, {1, 0}, {}, {{3, 8}}, false},
           {{4, 8}, {1, 0}, {}, {}, false, 4},
           {{4, 8}, {0, 1}, {}, {{4, 8}, {2, 1}}, true},
       }) {
    TransposePlan::Options opts;
    opts.elem_size_in_bytes = sizeof(float);
    opts.dims = c.dims;
    opts.permutation = c.perm;
    opts.transformation = c.to_f64 ? TransposePlan::Transformation::kEf57ToF64
                                   : TransposePlan::Transformation::kF64ToEf57;
    opts.dest_bits_per_element = c.dest_bits;
    for (const auto& t : c.in_tiling) {
      opts.input_tiling.push_back(TransposePlan::Tiling{t});
    }
    for (const auto& t : c.out_tiling) {
      opts.output_tiling.push_back(TransposePlan::Tiling{t});
    }
    EXPECT_THAT(TransposePlan::Create(opts),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }
}

TEST(TransposeTest, AllSupportedHighwayTargets) {
  const std::vector<TransposeTestCase> cases = {
      // Full 64 byte blocks and power of two SIMD remainder decompositions.
      TransposeTestCase({64, 64}, {1, 0}),
      TransposeTestCase({96, 112}, {1, 0}),
      TransposeTestCase({65, 115}, {1, 0}),
      TransposeTestCase({28, 30}, {1, 0}),
      TransposeTestCase({12, 15}, {1, 0}),
      // 3D transposes covering gather, scatter, and symmetric strides.
      TransposeTestCase({3, 68, 76}, {2, 0, 1}),
      TransposeTestCase({3, 68, 76}, {1, 2, 0}),
      TransposeTestCase({3, 68, 76}, {0, 2, 1}),
      // Output tiling with partial tile padding.
      TransposeTestCase({35, 70}, {1, 0}, /*input_tiling=*/{},
                        /*output_tiling=*/{8, 64}, /*input_striding=*/{},
                        /*tile_padding=*/uint8_t{0xA5}),
  };

  const absl::Cleanup reset_targets = [] {
    hwy::SetSupportedTargetsForTest(0);
  };
  for (int64_t target : hwy::SupportedAndGeneratedTargets()) {
    hwy::SetSupportedTargetsForTest(target);
    SCOPED_TRACE(hwy::TargetName(target));

    const int max_bytes = GetMaxTransposeInnerBlockSizeBytes(1);
    EXPECT_TRUE(max_bytes == 16 || max_bytes == 32 || max_bytes == 64);
    for (int elem_size : {2, 4, 8}) {
      EXPECT_EQ(GetMaxTransposeInnerBlockSizeBytes(elem_size), max_bytes);
    }
    EXPECT_EQ(GetMaxTransposeInnerBlockSizeBytes(16), 16);
    const int expected_cap =
        static_cast<int>(std::clamp<size_t>(hwy::VectorBytes(), 16, 64));
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
    EXPECT_EQ(max_bytes, expected_cap);
#else
    EXPECT_LE(max_bytes, expected_cap);
#endif

    for (int elem_size : {1, 2, 4, 8, 16}) {
      for (const TransposeTestCase& tc : cases) {
        SCOPED_TRACE(absl::StrFormat("%s,elem=%d", tc.ToString(), elem_size));
        ExecuteTest(tc, elem_size, /*parallelism=*/1,
                    TransposePlan::Transformation::kNone,
                    TransposePlan::ChunkContiguity::kNone,
                    /*use_execute_chunk=*/false);
      }
      // Negative (reversed) and zero (broadcast) input row strides across 64
      // byte blocks and halved remainder strips.
      for (int64_t row_stride : {int64_t{-96} * elem_size, int64_t{0}}) {
        TransposeTestCase strided_tc(
            {68, 96}, {1, 0}, /*input_tiling=*/{},
            /*output_tiling=*/{},
            /*input_striding=*/{row_stride, elem_size});
        SCOPED_TRACE(
            absl::StrFormat("%s,elem=%d", strided_tc.ToString(), elem_size));
        ExecuteTest(strided_tc, elem_size, /*parallelism=*/1,
                    TransposePlan::Transformation::kNone,
                    TransposePlan::ChunkContiguity::kNone,
                    /*use_execute_chunk=*/false);
      }
    }

    // Subbyte packing with 64 byte block and 32 byte remainder.
    TestPackIntN(/*bits_per_element=*/4, /*dims=*/{68, 96},
                 /*permutation=*/{1, 0}, /*input_tiling=*/{},
                 /*output_tiling=*/{}, /*input_striding=*/{},
                 /*num_threads=*/2, TransposePlan::ChunkContiguity::kNone,
                 /*expected_parallelism=*/1,
                 /*tile_padding=*/std::nullopt);

    // Ef57 conversion followed by 64 byte float transpose with remainders.
    constexpr int64_t kRows = 19;
    constexpr int64_t kCols = 18;
    std::vector<double> ef57_in(kRows * kCols);
    for (int64_t i = 0; i < kRows * kCols; ++i) {
      ef57_in[i] = static_cast<double>(i) * 1.0000001234567 - 25.5;
    }
    const std::array<int64_t, 3> ef57_dims = {kRows, kCols, 2};
    const std::array<int64_t, 3> ef57_perm = {1, 2, 0};
    TransposePlan::Options ef57_opts;
    ef57_opts.elem_size_in_bytes = sizeof(float);
    ef57_opts.dims = ef57_dims;
    ef57_opts.permutation = ef57_perm;
    ef57_opts.transformation = TransposePlan::Transformation::kF64ToEf57;
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<TransposePlan> ef57_plan,
                         TransposePlan::Create(ef57_opts));
    std::vector<float> ef57_out(kRows * kCols * 2, -1.0f);
    ef57_plan->Execute(ef57_in.data(), ef57_out.data());
    for (int64_t r = 0; r < kRows; ++r) {
      for (int64_t c = 0; c < kCols; ++c) {
        auto [exp_hi, exp_lo] = SplitF64ToF32(ef57_in[r * kCols + c]);
        EXPECT_EQ(ef57_out[(c * 2 + 0) * kRows + r], exp_hi);
        EXPECT_EQ(ef57_out[(c * 2 + 1) * kRows + r], exp_lo);
      }
    }
  }
}

namespace {

struct PackedTypeSpec {
  size_t elem_size;
  std::optional<int> subbyte_bits;
  int64_t pf;
  int64_t t0;
};

const PackedTypeSpec kPackedSpecs[] = {
    {2, std::nullopt, 2, 8},  // bf16: (8, 128)(2, 1)
    {1, std::nullopt, 4, 8},  // s8:   (8, 128)(4, 1)
    {1, 4, 8, 8},             // s4:   (8, 128)(8, 1)E(4)
    {1, 2, 16, 16},           // s2:   (16, 128)(16, 1)E(2)
    {1, 2, 16, 32},           // s2:   (32, 128)(16, 1)E(2)
    {1, 1, 32, 32},           // s1:   (32, 128)(32, 1)E(1)
    {1, 1, 32, 64},           // s1:   (64, 128)(32, 1)E(1)
};

}  // namespace

TEST(TransposeTest, MultiLevelTiling2DAllPackingFactors) {
  for (const PackedTypeSpec& spec : kPackedSpecs) {
    const std::vector<std::vector<int64_t>> tilings = {{spec.t0, 128},
                                                       {spec.pf, 1}};
    for (int64_t m : {int64_t{1}, int64_t{3}, spec.pf, spec.pf + 1, spec.t0,
                      spec.t0 + 3, 2 * spec.t0 + 1}) {
      for (int64_t n : {int64_t{1}, int64_t{70}, int64_t{128}, int64_t{129}}) {
        for (std::optional<uint8_t> pad :
             {std::optional<uint8_t>(std::nullopt),
              std::optional<uint8_t>(uint8_t{0x00}),
              std::optional<uint8_t>(uint8_t{0xaa})}) {
          for (bool chunked : {false, true}) {
            // Untiled [M, N] -> tiled [M, N] (interleave)
            ExecuteTest(TransposeTestCase::MultiLevel({m, n}, {0, 1}, {},
                                                      tilings, {}, pad),
                        spec.elem_size, /*parallelism=*/2,
                        TransposePlan::Transformation::kNone,
                        TransposePlan::ChunkContiguity::kOutput, chunked,
                        /*src_bits_per_element=*/std::nullopt,
                        /*dest_bits_per_element=*/spec.subbyte_bits);
            // Untiled [N, M] -> tiled [M, N] (2D transpose of grouped elements)
            ExecuteTest(TransposeTestCase::MultiLevel({n, m}, {1, 0}, {},
                                                      tilings, {}, pad),
                        spec.elem_size, /*parallelism=*/2,
                        TransposePlan::Transformation::kNone,
                        TransposePlan::ChunkContiguity::kOutput, chunked,
                        /*src_bits_per_element=*/std::nullopt,
                        /*dest_bits_per_element=*/spec.subbyte_bits);
          }
        }
        for (bool chunked : {false, true}) {
          // Tiled [M, N] -> untiled [M, N] (deinterleave)
          ExecuteTest(
              TransposeTestCase::MultiLevel({m, n}, {0, 1}, tilings, {}),
              spec.elem_size, /*parallelism=*/2,
              TransposePlan::Transformation::kNone,
              TransposePlan::ChunkContiguity::kInput, chunked,
              /*src_bits_per_element=*/spec.subbyte_bits);
          // Tiled [M, N] -> untiled [N, M] (2D transpose of grouped elements)
          ExecuteTest(
              TransposeTestCase::MultiLevel({m, n}, {1, 0}, tilings, {}),
              spec.elem_size, /*parallelism=*/2,
              TransposePlan::Transformation::kNone,
              TransposePlan::ChunkContiguity::kInput, chunked,
              /*src_bits_per_element=*/spec.subbyte_bits);
        }
      }
    }

    // Wide partial edge blocks exceeding the 2048-byte `Pipe` scratch cap
    // (`max_a = 2048 / (pf * elem_size) = 512 < 600`), forcing multi-block
    // partial interleave/deinterleave execution.
    const std::vector<std::vector<int64_t>> wide_tilings = {{spec.t0, 1024},
                                                            {spec.pf, 1}};
    const int64_t m_partial = spec.t0 + spec.pf - 1;
    for (std::optional<uint8_t> pad : {std::optional<uint8_t>(std::nullopt),
                                       std::optional<uint8_t>(uint8_t{0xaa})}) {
      for (bool chunked : {false, true}) {
        ExecuteTest(TransposeTestCase::MultiLevel({m_partial, 600}, {0, 1}, {},
                                                  wide_tilings, {}, pad),
                    spec.elem_size, /*parallelism=*/2,
                    TransposePlan::Transformation::kNone,
                    TransposePlan::ChunkContiguity::kOutput, chunked,
                    /*src_bits_per_element=*/std::nullopt,
                    /*dest_bits_per_element=*/spec.subbyte_bits);
      }
    }
    for (bool chunked : {false, true}) {
      ExecuteTest(TransposeTestCase::MultiLevel({m_partial, 600}, {0, 1},
                                                wide_tilings, {}),
                  spec.elem_size, /*parallelism=*/2,
                  TransposePlan::Transformation::kNone,
                  TransposePlan::ChunkContiguity::kInput, chunked,
                  /*src_bits_per_element=*/spec.subbyte_bits);
    }
  }
}

TEST(TransposeTest, ThreeLevelTilingAndCompactTiles) {
  // 3-level tiling (64, 128)(8, 128)(2, 1) on bf16 and (64, 128)(8, 128)(8, 1)
  // on s4, including partial dimensions at every level.
  const std::vector<std::vector<int64_t>> bf16_3lvl = {
      {64, 128}, {8, 128}, {2, 1}};
  const std::vector<std::vector<int64_t>> s4_3lvl = {
      {64, 128}, {8, 128}, {8, 1}};
  for (int64_t m : {5, 16, 17, 59, 62, 64, 69}) {
    for (int64_t n : {13, 128, 130}) {
      for (bool chunked : {false, true}) {
        ExecuteTest(TransposeTestCase::MultiLevel({m, n}, {0, 1}, {}, bf16_3lvl,
                                                  {}, uint8_t{0x55}),
                    /*elem_size=*/2, /*parallelism=*/2,
                    TransposePlan::Transformation::kNone,
                    TransposePlan::ChunkContiguity::kOutput, chunked);
        ExecuteTest(TransposeTestCase::MultiLevel({n, m}, {1, 0}, {}, bf16_3lvl,
                                                  {}, uint8_t{0x55}),
                    /*elem_size=*/2, /*parallelism=*/2,
                    TransposePlan::Transformation::kNone,
                    TransposePlan::ChunkContiguity::kOutput, chunked);
        ExecuteTest(
            TransposeTestCase::MultiLevel({m, n}, {1, 0}, bf16_3lvl, {}),
            /*elem_size=*/2, /*parallelism=*/2,
            TransposePlan::Transformation::kNone,
            TransposePlan::ChunkContiguity::kInput, chunked);
        ExecuteTest(TransposeTestCase::MultiLevel({n, m}, {1, 0}, {}, s4_3lvl,
                                                  {}, uint8_t{0x0a}),
                    /*elem_size=*/1, /*parallelism=*/2,
                    TransposePlan::Transformation::kNone,
                    TransposePlan::ChunkContiguity::kOutput, chunked,
                    /*src_bits_per_element=*/std::nullopt,
                    /*dest_bits_per_element=*/4);
        ExecuteTest(TransposeTestCase::MultiLevel({m, n}, {1, 0}, s4_3lvl, {}),
                    /*elem_size=*/1, /*parallelism=*/2,
                    TransposePlan::Transformation::kNone,
                    TransposePlan::ChunkContiguity::kInput, chunked,
                    /*src_bits_per_element=*/4);
      }
    }
  }

  // Compact T0 == pf tiles: (2, 128)(2, 1) bf16 and (4, 128)(4, 1) s8.
  for (bool chunked : {false, true}) {
    ExecuteTest(TransposeTestCase::MultiLevel(
                    {5, 70}, {1, 0}, {}, {{2, 128}, {2, 1}}, {}, uint8_t{0xff}),
                /*elem_size=*/2, /*parallelism=*/2,
                TransposePlan::Transformation::kNone,
                TransposePlan::ChunkContiguity::kOutput, chunked);
    ExecuteTest(TransposeTestCase::MultiLevel(
                    {7, 70}, {1, 0}, {}, {{4, 128}, {4, 1}}, {}, uint8_t{0xff}),
                /*elem_size=*/1, /*parallelism=*/2,
                TransposePlan::Transformation::kNone,
                TransposePlan::ChunkContiguity::kOutput, chunked);
  }
}

TEST(TransposeTest, MultiLevelNegativeAndZeroInputStrides) {
  const std::vector<std::vector<int64_t>> bf16_tilings = {{8, 128}, {2, 1}};
  // Negative outer stride with positive inner stride.
  for (bool chunked : {false, true}) {
    ExecuteTest(
        TransposeTestCase::MultiLevel({11, 70}, {0, 1}, {}, bf16_tilings,
                                      {-140, 2}, uint8_t{0x00}),
        /*elem_size=*/2, /*parallelism=*/2,
        TransposePlan::Transformation::kNone,
        TransposePlan::ChunkContiguity::kOutput, chunked);
    ExecuteTest(
        TransposeTestCase::MultiLevel({70, 11}, {1, 0}, {}, bf16_tilings,
                                      {-22, 2}, uint8_t{0x00}),
        /*elem_size=*/2, /*parallelism=*/2,
        TransposePlan::Transformation::kNone,
        TransposePlan::ChunkContiguity::kOutput, chunked);
    // 4-bit output packing with negative outer input stride.
    ExecuteTest(
        TransposeTestCase::MultiLevel({13, 70}, {0, 1}, {}, {{8, 128}, {8, 1}},
                                      {-70, 1}, uint8_t{0x0a}),
        /*elem_size=*/1, /*parallelism=*/2,
        TransposePlan::Transformation::kNone,
        TransposePlan::ChunkContiguity::kOutput, chunked,
        /*src_bits_per_element=*/std::nullopt, /*dest_bits_per_element=*/4);
  }
  // Zero (broadcast) stride on one dimension.
  ExecuteTest(TransposeTestCase::MultiLevel({11, 70}, {0, 1}, {}, bf16_tilings,
                                            {0, 2}, uint8_t{0xff}),
              /*elem_size=*/2, /*parallelism=*/1,
              TransposePlan::Transformation::kNone,
              TransposePlan::ChunkContiguity::kNone,
              /*use_execute_chunk=*/false);
  ExecuteTest(TransposeTestCase::MultiLevel({11, 70}, {0, 1}, {}, bf16_tilings,
                                            {2, 0}, uint8_t{0xff}),
              /*elem_size=*/2, /*parallelism=*/1,
              TransposePlan::Transformation::kNone,
              TransposePlan::ChunkContiguity::kNone,
              /*use_execute_chunk=*/false);
  // Unaligned kInterleave output packing with unset tile_padding must
  // zero-initialize unused rows inside the per-chunk scratch buffer.
  for (bool chunked : {false, true}) {
    ExecuteTest(
        TransposeTestCase::MultiLevel({5, 16}, {0, 1}, {}, {{9, 128}, {3, 1}}),
        /*elem_size=*/1, /*parallelism=*/2,
        TransposePlan::Transformation::kNone,
        TransposePlan::ChunkContiguity::kOutput, chunked,
        /*src_bits_per_element=*/std::nullopt,
        /*dest_bits_per_element=*/4);
  }
}

TEST(TransposeTest, WidenedElementKernelSelection) {
  using transpose_internal::FlattenedPlan;
  auto build = [](int elem_size, absl::Span<const int64_t> dims,
                  absl::Span<const int64_t> perm,
                  std::vector<absl::Span<const int64_t>> in_tiling = {},
                  std::vector<absl::Span<const int64_t>> out_tiling = {},
                  std::optional<int> src_bits = std::nullopt,
                  std::optional<int> dst_bits = std::nullopt) {
    transpose_internal::PlanOptions o;
    o.elem_size_in_bytes = elem_size;
    o.dims = dims;
    o.permutation = perm;
    o.input_tiling = std::move(in_tiling);
    o.output_tiling = std::move(out_tiling);
    o.src_bits_per_element = src_bits;
    o.dest_bits_per_element = dst_bits;
    return transpose_internal::BuildTransposePlan(o);
  };
  ASSERT_OK_AND_ASSIGN(FlattenedPlan p2x2, build(2, {64, 64, 2}, {1, 0, 2}));
  EXPECT_TRUE(PlanHasTranspose2DOp(p2x2, 4));
  ASSERT_OK_AND_ASSIGN(FlattenedPlan p1x4, build(1, {64, 64, 4}, {1, 0, 2}));
  EXPECT_TRUE(PlanHasTranspose2DOp(p1x4, 4));
  ASSERT_OK_AND_ASSIGN(FlattenedPlan p4d,
                       build(1, {16, 2, 16, 4}, {2, 1, 0, 3}));
  EXPECT_TRUE(PlanHasTranspose2DOp(p4d, 4));
  ASSERT_OK_AND_ASSIGN(FlattenedPlan p_int, build(2, {3, 64, 2}, {1, 0, 2}));
  EXPECT_TRUE(PlanHasOp(p_int, GetInterleaveOp(/*elem_bits=*/32, /*k=*/3)));

  // Folded transposed `s4[512, 512]` `(8, 128)(8, 1)` pack/unpack and
  // `bf16[512, 512]` `(8, 128)(2, 1)` D2H select 4-byte SIMD `Transpose2D`
  // (with contiguous `db = 16` on bf16 D2H via L1 lane-loop blocking).
  const int64_t t0[] = {8, 128}, t1_s4[] = {8, 1}, t1_bf16[] = {2, 1};
  for (bool pack : {true, false}) {
    ASSERT_OK_AND_ASSIGN(
        FlattenedPlan plan,
        pack ? build(1, {512, 512}, {1, 0}, {}, {t0, t1_s4}, {}, 4)
             : build(1, {512, 512}, {1, 0}, {t0, t1_s4}, {}, 4, {}));
    EXPECT_TRUE(PlanHasTranspose2DOp(plan, 4)) << pack;
    EXPECT_FALSE(PlanHasOp(plan, transpose_internal::GetScalarTranspose2DOp(4)))
        << pack;
    EXPECT_FALSE(PlanHasTranspose2DOp(plan, 1)) << pack;
  }
  ASSERT_OK_AND_ASSIGN(FlattenedPlan bf16_d2h,
                       build(2, {512, 512}, {1, 0}, {t0, t1_bf16}));
  const TransposeOp::Fn fn4 = GetTransposeMacroKernelOp(4, 4);
  EXPECT_TRUE(absl::c_any_of(bf16_d2h.chunk_ops[0], [&](const TransposeOp& op) {
    return op.fn == fn4 && op.db == 16 && op.a_elems == 16 && op.b_elems == 4;
  }));
}

TEST(TransposeTest, StagedInterleaveSelection) {
  const int64_t t8[] = {8, 128}, t4[] = {4, 16}, k2[] = {2, 1}, k4[] = {4, 1},
                k8[] = {8, 1}, p210[] = {2, 1, 0}, p201[] = {2, 0, 1},
                p120[] = {1, 2, 0}, p2103[] = {2, 1, 0, 3};
  // `w > 0`: Interleave<bits, k> + Transpose2D<w> (and D2H reverse).
  // `w == 0`: RGB Deinterleave<es*8, 3> + Interleave<bits, k> (and reverse).
  auto check = [&](size_t es, absl::Span<const int64_t> fwd,
                   absl::Span<const int64_t> rev, absl::Span<const int64_t> pf,
                   std::vector<absl::Span<const int64_t>> til,
                   std::optional<int> sb, int bits, int k, int w,
                   std::optional<uint8_t> pad = std::nullopt) {
    auto h2d =
        transpose_internal::BuildTransposePlan({.elem_size_in_bytes = es,
                                                .dims = fwd,
                                                .permutation = pf,
                                                .output_tiling = til,
                                                .dest_bits_per_element = sb,
                                                .tile_padding = pad});
    auto d2h = transpose_internal::BuildTransposePlan(
        {.elem_size_in_bytes = es,
         .dims = rev,
         .permutation = til.empty() ? pf : p120,
         .input_tiling = til,
         .src_bits_per_element = sb});
    CHECK_OK(h2d);
    CHECK_OK(d2h);
    EXPECT_GT(h2d->scratch_size, 0);
    EXPECT_GT(d2h->scratch_size, 0);
    const int in_bits = static_cast<int>(es * 8);
    EXPECT_TRUE(PlanHasOp(*h2d, GetInterleaveOp(bits, k)) &&
                (w > 0 ? PlanHasTranspose2DOp(*h2d, w)
                       : PlanHasOp(*h2d, GetDeinterleaveOp(in_bits, 3))));
    EXPECT_TRUE(PlanHasOp(*d2h, GetDeinterleaveOp(bits, k)) &&
                (w > 0 ? PlanHasTranspose2DOp(*d2h, w)
                       : PlanHasOp(*d2h, GetInterleaveOp(in_bits, 3))));
    return *std::move(h2d);
  };
  check(2, {2, 33, 35}, {35, 33, 2}, p210, {}, {}, 16, 2, 4);
  check(1, {4, 33, 35}, {35, 33, 4}, p210, {}, {}, 8, 4, 4);
  check(2, {2, 33, 35, 2}, {35, 33, 2, 2}, p2103, {}, {}, 32, 2, 8);
  check(1, {8, 16, 16}, {16, 8, 16}, p201, {t8, k8}, 4, 4, 8, 4);
  check(1, {29, 130, 3}, {3, 29, 130}, p201, {t8, k4}, {}, 8, 4, 0);
  check(2, {29, 130, 3}, {3, 29, 130}, p201, {t8, k2}, {}, 16, 2, 0);
  check(1, {29, 130, 3}, {3, 29, 130}, p201, {t8, k8}, 4, 4, 8, 0);
  // Partial `k` avoids 1-byte `Transpose2D` and drops covered output `OpFill`.
  auto pk = check(1, {3, 16, 16}, {16, 3, 16}, p201, {t4, k4}, {}, 8, 4, 4,
                  uint8_t{0x5a});
  EXPECT_FALSE(PlanHasTranspose2DOp(pk, 1));
  EXPECT_EQ(absl::c_count_if(pk.chunk_ops[0],
                             [](const TransposeOp& op) {
                               return op.fn == transpose_internal::OpFill;
                             }),
            1);
}

TEST(TransposeTest, NestedTilingLowersToSimdKernels) {
  // Verify 1D packed and left-padded 1D layouts lower directly to SIMD
  // Interleave / Deinterleave kernels.
  using transpose_internal::FlattenedPlan;
  static constexpr int64_t kDims[] = {300};
  static constexpr int64_t kPerm[] = {0};
  static constexpr int64_t kT0[] = {1024};
  static constexpr int64_t kLanes[] = {128};
  static constexpr int64_t kTile2D[] = {8, 128};
  static constexpr int64_t kK8[] = {8, 1};
  for (const std::vector<absl::Span<const int64_t>>& t :
       std::vector<std::vector<absl::Span<const int64_t>>>{{kT0, kLanes, kK8},
                                                           {kTile2D, kK8}}) {
    ASSERT_OK_AND_ASSIGN(
        FlattenedPlan h2d,
        transpose_internal::BuildTransposePlan({.elem_size_in_bytes = 1,
                                                .dims = kDims,
                                                .permutation = kPerm,
                                                .output_tiling = t,
                                                .dest_bits_per_element = 4,
                                                .tile_padding = uint8_t{0}}));
    EXPECT_TRUE(PlanHasOp(h2d, GetInterleaveOp(4, 8)));
    ASSERT_OK_AND_ASSIGN(
        FlattenedPlan d2h,
        transpose_internal::BuildTransposePlan({.elem_size_in_bytes = 1,
                                                .dims = kDims,
                                                .permutation = kPerm,
                                                .input_tiling = t,
                                                .src_bits_per_element = 4}));
    EXPECT_TRUE(PlanHasOp(d2h, GetDeinterleaveOp(4, 8)));
  }

  // Non-dividing inner subtiles and non-positive tile dims are rejected.
  static constexpr int64_t kBadT0[] = {512};
  static constexpr int64_t kT100[] = {100};
  static constexpr int64_t kT32[] = {32};
  static constexpr int64_t kK3[] = {3, 1};
  static constexpr int64_t kK23[] = {2, 3};
  static constexpr int64_t kZero[] = {0};
  static constexpr int64_t kNeg[] = {-1, 128};
  const std::vector<std::vector<absl::Span<const int64_t>>> kBad = {
      {kTile2D, kK3},
      {kT100, kT32},
      {kT0, kLanes, kK3},
      {kT0, kLanes, kK23},
      {kBadT0, kLanes, kK8},
      {kZero},
      {kNeg},
  };
  for (const auto& bad : kBad) {
    EXPECT_EQ(transpose_internal::BuildTransposePlan({.elem_size_in_bytes = 1,
                                                      .dims = kDims,
                                                      .permutation = kPerm,
                                                      .output_tiling = bad})
                  .status()
                  .code(),
              absl::StatusCode::kInvalidArgument);
  }
}

TEST(TransposeTest, SubbyteUnpack1DAndUnaligned) {
  // Explicit byte-level input_striding is rejected for sub-byte inputs.
  {
    const int64_t dims[] = {4, 8};
    const int64_t perm[] = {0, 1};
    const int64_t strides[] = {4, 1};
    TransposePlan::Options o;
    o.elem_size_in_bytes = 1;
    o.dims = dims;
    o.permutation = perm;
    o.input_striding = TransposePlan::Striding{strides};
    o.src_bits_per_element = 4;
    EXPECT_THAT(TransposePlan::Create(o),
                absl_testing::StatusIs(absl::StatusCode::kInvalidArgument));
  }

  // EF57 dimension sorting must prefer an even-sized stride-1 dimension last
  // even when another stride-1 dimension is larger and odd.
  {
    const int64_t dims[] = {2, 3, 5};
    const int64_t perm[] = {0, 1, 2};
    const int64_t strides[] = {4, 4, 8};
    TransposePlan::Options o;
    o.elem_size_in_bytes = sizeof(float);
    o.dims = dims;
    o.permutation = perm;
    o.input_striding = TransposePlan::Striding{strides};
    o.transformation = TransposePlan::Transformation::kF64ToEf57;
    EXPECT_OK(TransposePlan::Create(o));
  }
}

TEST(TransposeTest, OuterStrideTieBreaking) {
  // Single-tile [5, 7] with input_tiling (8, 128)(2, 1): both dimensions have
  // the same outer-tile stride (2048 bytes), so dimension sorting must break
  // the tie using the inner-tile stride rather than collapsing to `memcpy`.
  const int64_t dims[] = {5, 7};
  const int64_t perm[] = {0, 1};
  const int64_t t0[] = {8, 128};
  const int64_t t1[] = {2, 1};
  transpose_internal::PlanOptions o;
  o.elem_size_in_bytes = 2;
  o.dims = dims;
  o.permutation = perm;
  o.input_tiling = {t0, t1};
  ASSERT_OK_AND_ASSIGN(auto plan, transpose_internal::BuildTransposePlan(o));
  EXPECT_TRUE(PlanHasAnyInterleaveOp(plan, /*elem_bits=*/16));
  ExecuteTest(
      TransposeTestCase::MultiLevel({5, 7}, {0, 1}, {{8, 128}, {2, 1}}, {}),
      /*elem_size=*/2, /*parallelism=*/1, TransposePlan::Transformation::kNone,
      TransposePlan::ChunkContiguity::kNone, /*use_execute_chunk=*/false);
}

TEST(TransposeTest, PartialTileInterleaveDropsRedundantPadding) {
  // Partial-tile `Interleave` already fills all `k` rows of a `(k, 1)` subtile
  // via scratch, so `OptimizePlan` should not leave a second strided `OpFill`
  // (`count >= 8`, `db = k * elem_size`) over those same slots, including when
  // `row_mid` sits outside `col_ext` (e.g. `15 x 1024`, `35 x 640`) or on
  // sub-byte `Pack4` `(8, 128)(8, 1)`.
  auto has_strided_row_fill = [](const transpose_internal::FlattenedPlan& p) {
    for (const auto& ops : p.chunk_ops) {
      for (const TransposeOp& op : ops) {
        if (op.fn == &transpose_internal::OpFill && op.count >= 8 &&
            op.db <= 16) {
          return true;
        }
      }
    }
    return false;
  };
  struct Case {
    std::vector<int64_t> dims;
    std::vector<std::vector<int64_t>> output_tiling;
    int elem_size;
    std::optional<int> dst_bits;
  };
  constexpr int64_t kIdentityPerm[] = {0, 1};
  for (const Case& tc : std::vector<Case>{
           {{1, 512}, {{2, 128}, {2, 1}}, 2, std::nullopt},
           {{1, 512}, {{4, 128}, {2, 1}}, 2, std::nullopt},
           {{15, 1024}, {{8, 128}, {2, 1}}, 2, std::nullopt},
           {{35, 640}, {{8, 128}, {2, 1}}, 2, std::nullopt},
           {{35, 641}, {{8, 128}, {2, 1}}, 2, std::nullopt},
           {{3, 140}, {{8, 128}, {2, 1}}, 2, std::nullopt},
           {{1, 129}, {{2, 128}, {2, 1}}, 2, std::nullopt},
           {{1, 130}, {{2, 128}, {2, 1}}, 2, std::nullopt},
           {{3, 512}, {{8, 128}, {8, 1}}, 1, 4},
           {{3, 129}, {{8, 128}, {8, 1}}, 1, 4},
       }) {
    SCOPED_TRACE(absl::StrJoin(tc.dims, "x"));
    transpose_internal::PlanOptions o;
    o.elem_size_in_bytes = tc.elem_size;
    o.dims = tc.dims;
    o.permutation = kIdentityPerm;
    for (const auto& t : tc.output_tiling) {
      o.output_tiling.push_back(t);
    }
    o.dest_bits_per_element = tc.dst_bits;
    o.tile_padding = uint8_t{0x5a};
    ASSERT_OK_AND_ASSIGN(auto plan, transpose_internal::BuildTransposePlan(o));
    EXPECT_FALSE(has_strided_row_fill(plan));
    ExecuteTest(TransposeTestCase::MultiLevel(tc.dims, {0, 1}, {},
                                              tc.output_tiling, {}, 0x5a),
                tc.elem_size, /*parallelism=*/1,
                TransposePlan::Transformation::kNone,
                TransposePlan::ChunkContiguity::kNone,
                /*use_execute_chunk=*/false,
                /*src_bits_per_element=*/std::nullopt, tc.dst_bits);
  }
}

TEST(TransposeTest, L1TransposeTileLoopOrdering) {
  // On `float[256, 64, 64, 3]` perm `{1, 3, 2, 0}`, L1 blocking splits dim 0
  // (256) into 16 x 16 and dim 3 (3) into 2 + 1 before `ChooseLoopOrder`,
  // hoisting both outer split loops outside `dim2` (`count = 64, da = 12,
  // db = 1024`), which fuses directly into `count = 64` on both
  // `Transpose2D(2, 16)` and the `Transpose2D(1, 16)` tail.
  {
    const int64_t dims[] = {256, 64, 64, 3};
    const int64_t perm[] = {1, 3, 2, 0};
    transpose_internal::PlanOptions o;
    o.elem_size_in_bytes = 4;
    o.dims = dims;
    o.permutation = perm;
    ASSERT_OK_AND_ASSIGN(auto plan, transpose_internal::BuildTransposePlan(o));
    const TransposeOp::Fn simd2_fn = GetTransposeMacroKernelOp(4, 2);
    const TransposeOp::Fn scalar_fn =
        transpose_internal::GetScalarTranspose2DOp(4);
    ASSERT_NE(simd2_fn, nullptr);
    bool found_simd = false;
    bool found_tail = false;
    for (const TransposeOp& op : plan.chunk_ops[0]) {
      if (op.fn == simd2_fn) {
        found_simd = true;
        EXPECT_EQ(op.count, 64);
        EXPECT_EQ(op.da, 12);
        EXPECT_EQ(op.db, 1024);
        EXPECT_EQ(op.a_elems, 2);
        EXPECT_EQ(op.b_elems, 16);
      } else if (op.fn == scalar_fn) {
        found_tail = true;
        EXPECT_EQ(op.count, 64);
        EXPECT_EQ(op.da, 12);
        EXPECT_EQ(op.db, 1024);
        EXPECT_EQ(op.a_elems, 1);
        EXPECT_EQ(op.b_elems, 16);
      }
    }
    EXPECT_TRUE(found_simd);
    EXPECT_TRUE(found_tail);
  }
}

TEST(TransposeTest, MultiLevelValidationAndCacheKey) {
  const int64_t dims[] = {16, 128};
  const int64_t perm[] = {0, 1};
  const int64_t t0[] = {8, 128};
  const int64_t bad_sub[] = {3, 1};
  const int64_t sub2[] = {2, 1};
  const int64_t sub4[] = {4, 1};

  // Subtiling not dividing enclosing tiling -> InvalidArgument.
  {
    TransposePlan::Options o;
    o.elem_size_in_bytes = 2;
    o.dims = dims;
    o.permutation = perm;
    o.output_tiling = {TransposePlan::Tiling{t0},
                       TransposePlan::Tiling{bad_sub}};
    EXPECT_EQ(TransposePlan::Create(o).status().code(),
              absl::StatusCode::kInvalidArgument);
  }
  // Both src_bits_per_element and dest_bits_per_element -> InvalidArgument.
  {
    TransposePlan::Options o;
    o.elem_size_in_bytes = 1;
    o.dims = dims;
    o.permutation = perm;
    o.src_bits_per_element = 4;
    o.dest_bits_per_element = 4;
    EXPECT_EQ(TransposePlan::Create(o).status().code(),
              absl::StatusCode::kInvalidArgument);
  }
  // Invalid src_bits_per_element -> InvalidArgument.
  {
    TransposePlan::Options o;
    o.elem_size_in_bytes = 1;
    o.dims = dims;
    o.permutation = perm;
    o.src_bits_per_element = 3;
    EXPECT_EQ(TransposePlan::Create(o).status().code(),
              absl::StatusCode::kInvalidArgument);
  }

  // TransposePlanCache distinguishes different multi-level tilings and
  // src_bits_per_element.
  TransposePlanCache cache(8);
  TransposePlan::Options o1;
  o1.elem_size_in_bytes = 1;
  o1.dims = dims;
  o1.permutation = perm;
  o1.output_tiling = {TransposePlan::Tiling{t0}, TransposePlan::Tiling{sub2}};
  TransposePlan::Options o2 = o1;
  o2.output_tiling = {TransposePlan::Tiling{t0}, TransposePlan::Tiling{sub4}};
  ASSERT_OK_AND_ASSIGN(auto p1, cache.GetOrCreate(o1));
  ASSERT_OK_AND_ASSIGN(auto p2, cache.GetOrCreate(o2));
  ASSERT_OK_AND_ASSIGN(auto p1_hit, cache.GetOrCreate(o1));
  EXPECT_NE(p1, p2);
  EXPECT_EQ(p1, p1_hit);

  TransposePlan::Options u1;
  u1.elem_size_in_bytes = 1;
  u1.dims = dims;
  u1.permutation = perm;
  u1.src_bits_per_element = 4;
  TransposePlan::Options u2 = u1;
  u2.src_bits_per_element = 2;
  ASSERT_OK_AND_ASSIGN(auto pu1, cache.GetOrCreate(u1));
  ASSERT_OK_AND_ASSIGN(auto pu2, cache.GetOrCreate(u2));
  EXPECT_NE(pu1, pu2);

  // `chunk_leading_dim_as_planes` validation and cache-key distinction.
  using CC = TransposePlan::ChunkContiguity;
  const std::vector<int64_t> plane_dims = {2, 8, 16};
  const std::vector<int64_t> plane_perm = {0, 1, 2};
  const std::vector<int64_t> plane_strides = {512, 64, 4};
  auto bad_plane = [&](TransposePlan::Options o) {
    if (o.elem_size_in_bytes == 0) {
      o.elem_size_in_bytes = 4;
    }
    if (o.dims.empty() && o.permutation.empty()) {
      o.dims = plane_dims;
      o.permutation = plane_perm;
    }
    o.chunk_leading_dim_as_planes = true;
    return TransposePlan::Create(o).status().code();
  };
  EXPECT_EQ(TransposePlan::Create({.elem_size_in_bytes = 4,
                                   .chunk_contiguity = CC::kOutput,
                                   .chunk_leading_dim_as_planes = true})
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(bad_plane({}), absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(bad_plane({.input_striding = TransposePlan::Striding{plane_strides},
                       .chunk_contiguity = CC::kInput}),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(bad_plane({.output_tiling = {TransposePlan::Tiling{plane_dims}},
                       .chunk_contiguity = CC::kOutput}),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(bad_plane({.elem_size_in_bytes = 1,
                       .dest_bits_per_element = 4,
                       .chunk_contiguity = CC::kOutput}),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(bad_plane({.elem_size_in_bytes = 1,
                       .src_bits_per_element = 4,
                       .chunk_contiguity = CC::kInput}),
            absl::StatusCode::kInvalidArgument);
  TransposePlan::Options pl1{.elem_size_in_bytes = 4,
                             .dims = plane_dims,
                             .permutation = plane_perm,
                             .num_threads = 2,
                             .chunk_contiguity = CC::kOutput,
                             .chunk_leading_dim_as_planes = false};
  TransposePlan::Options pl2 = pl1;
  pl2.chunk_leading_dim_as_planes = true;
  ASSERT_OK_AND_ASSIGN(auto ppl1, cache.GetOrCreate(pl1));
  ASSERT_OK_AND_ASSIGN(auto ppl2, cache.GetOrCreate(pl2));
  EXPECT_NE(ppl1, ppl2);
}

TEST(TransposeTest, ChunkAlignmentValidationAndCacheKey) {
  using CC = TransposePlan::ChunkContiguity;
  const int64_t dims[] = {2, 8, 16};
  const int64_t perm[] = {0, 1, 2};
  const std::vector<int64_t> strides = {512, 64, 4};
  EXPECT_EQ(TransposePlan::Create({.elem_size_in_bytes = 4,
                                   .dims = dims,
                                   .permutation = perm,
                                   .chunk_contiguity = CC::kOutput,
                                   .chunk_alignment_bytes = 0})
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(TransposePlan::Create({.elem_size_in_bytes = 4,
                                   .dims = dims,
                                   .permutation = perm,
                                   .chunk_contiguity = CC::kNone,
                                   .chunk_alignment_bytes = 64})
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(
      TransposePlan::Create({.elem_size_in_bytes = 4,
                             .dims = dims,
                             .permutation = perm,
                             .input_striding = TransposePlan::Striding{strides},
                             .chunk_contiguity = CC::kInput,
                             .chunk_alignment_bytes = 64})
          .status()
          .code(),
      absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(TransposePlan::Create({.elem_size_in_bytes = 4,
                                   .dims = dims,
                                   .permutation = perm,
                                   .chunk_contiguity = CC::kOutput,
                                   .chunk_alignment_bytes = 64 * 1024})
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);

  TransposePlanCache cache(8);
  TransposePlan::Options al1{.elem_size_in_bytes = 4,
                             .dims = dims,
                             .permutation = perm,
                             .num_threads = 2,
                             .chunk_contiguity = CC::kOutput,
                             .chunk_alignment_bytes = 64};
  TransposePlan::Options al2 = al1;
  al2.chunk_alignment_bytes = 128;
  ASSERT_OK_AND_ASSIGN(auto pal1, cache.GetOrCreate(al1));
  ASSERT_OK_AND_ASSIGN(auto pal2, cache.GetOrCreate(al2));
  EXPECT_NE(pal1, pal2);
}

struct ChunkAlignmentCase {
  TransposeTestCase test_case;
  int elem_size;
  int num_threads;
  TransposePlan::ChunkContiguity chunk_contiguity;
  int64_t chunk_alignment_bytes;
  std::optional<int> src_bits_per_element;
  std::optional<int> dest_bits_per_element;
  std::optional<int> expected_parallelism;
};

class ChunkAlignmentTransposeTest
    : public ::testing::TestWithParam<ChunkAlignmentCase> {};

TEST_P(ChunkAlignmentTransposeTest, ExecuteChunk) {
  const ChunkAlignmentCase& tc = GetParam();
  ExecuteTest(tc.test_case, tc.elem_size, tc.num_threads,
              TransposePlan::Transformation::kNone, tc.chunk_contiguity,
              /*use_execute_chunk=*/true, tc.src_bits_per_element,
              tc.dest_bits_per_element, /*chunk_leading_dim_as_planes=*/false,
              tc.chunk_alignment_bytes, tc.expected_parallelism);
}

INSTANTIATE_TEST_SUITE_P(
    ChunkAlignment, ChunkAlignmentTransposeTest,
    ::testing::Values(
        // Coalesced (2, 15) = 30 slices of odd-512 B stride splits 16 + 14.
        ChunkAlignmentCase{
            TransposeTestCase::MultiLevel({2, 15, 126, 257}, {0, 1, 2, 3}, {},
                                          {{2, 128}, {2, 1}}, {}, uint8_t{0}),
            /*elem_size=*/2, /*num_threads=*/2,
            TransposePlan::ChunkContiguity::kOutput, 1024, std::nullopt,
            std::nullopt, /*expected_parallelism=*/2},
        // Uncoalesceable outer dim of extent 2 with odd-512 B stride degrades
        // to 1 chunk.
        ChunkAlignmentCase{
            TransposeTestCase::MultiLevel({15, 2, 126, 257}, {1, 0, 2, 3}, {},
                                          {{2, 128}, {2, 1}}, {}, uint8_t{0}),
            /*elem_size=*/2, /*num_threads=*/2,
            TransposePlan::ChunkContiguity::kOutput, 1024, std::nullopt,
            std::nullopt, /*expected_parallelism=*/1},
        // Sub-byte packed S4 on contiguous output (512 B tiles -> step 2).
        ChunkAlignmentCase{
            TransposeTestCase::MultiLevel({10, 128, 384}, {0, 1, 2}, {},
                                          {{8, 128}, {8, 1}}, {}, uint8_t{0}),
            /*elem_size=*/1, /*num_threads=*/4,
            TransposePlan::ChunkContiguity::kOutput, 1024, std::nullopt, 4,
            /*expected_parallelism=*/std::nullopt},
        // Sub-byte unpacked S4 on contiguous input with odd-512 B remainder.
        ChunkAlignmentCase{
            TransposeTestCase::MultiLevel({9, 8, 128}, {0, 1, 2},
                                          {{8, 128}, {8, 1}}, {}),
            /*elem_size=*/1, /*num_threads=*/3,
            TransposePlan::ChunkContiguity::kInput, 1024, 4, std::nullopt,
            /*expected_parallelism=*/3}));

struct MultiPlaneCase {
  TransposeTestCase test_case;
  TransposePlan::Transformation transformation;
  TransposePlan::ChunkContiguity chunk_contiguity;
};

class MultiPlaneChunkedTransposeTest
    : public ::testing::TestWithParam<MultiPlaneCase> {};

TEST_P(MultiPlaneChunkedTransposeTest, ExecuteChunk) {
  const MultiPlaneCase& tc = GetParam();
  ExecuteTest(tc.test_case, sizeof(float), /*parallelism=*/4, tc.transformation,
              tc.chunk_contiguity, /*use_execute_chunk=*/true,
              /*src_bits_per_element=*/std::nullopt,
              /*dest_bits_per_element=*/std::nullopt,
              /*chunk_leading_dim_as_planes=*/true);
}

std::vector<MultiPlaneCase> GetMultiPlaneCases() {
  using CC = TransposePlan::ChunkContiguity;
  using Xf = TransposePlan::Transformation;
  return {
      {TransposeTestCase({12, 13, 130, 2}, {3, 0, 1, 2}, {}, {8, 128}, {},
                         uint8_t{0}),
       Xf::kNone, CC::kOutput},
      {TransposeTestCase({2, 12, 13, 130}, {1, 2, 3, 0}, {8, 128}, {}),
       Xf::kNone, CC::kInput},
      {TransposeTestCase({12, 13, 130, 2}, {3, 0, 1, 2}, {}, {8, 128}, {},
                         uint8_t{0}),
       Xf::kF64ToEf57, CC::kOutput},
      {TransposeTestCase({2, 12, 13, 130}, {1, 2, 3, 0}, {8, 128}, {}),
       Xf::kEf57ToF64, CC::kInput},
      {TransposeTestCase({12, 13, 130, 4}, {3, 0, 1, 2}, {}, {8, 128}, {},
                         uint8_t{0}),
       Xf::kF64ToEf57, CC::kOutput},
      {TransposeTestCase({4, 12, 13, 130}, {1, 2, 3, 0}, {8, 128}, {}),
       Xf::kEf57ToF64, CC::kInput},
      {TransposeTestCase({2061, 2}, {1, 0}, {}, {1024}, {}, uint8_t{0}),
       Xf::kNone, CC::kOutput},
      {TransposeTestCase({2, 2061}, {1, 0}, {1024}, {}), Xf::kNone, CC::kInput},
      {TransposeTestCase({16, 128, 1}, {2, 0, 1}, {}, {8, 128}, {}, uint8_t{0}),
       Xf::kNone, CC::kOutput},
      {TransposeTestCase({1, 16, 128}, {1, 2, 0}, {8, 128}, {}), Xf::kNone,
       CC::kInput},
  };
}

INSTANTIATE_TEST_SUITE_P(MultiPlaneChunkedTransposeTestInstance,
                         MultiPlaneChunkedTransposeTest,
                         ::testing::ValuesIn(GetMultiPlaneCases()));

}  // namespace xla
