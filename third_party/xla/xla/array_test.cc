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

#include "xla/array.h"

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "Eigen/Core"
#include "xla/hlo/testlib/test.h"

namespace xla {
namespace {

TEST(ArrayTest, UninitializedDimsCtor) {
  Array<int> uninit({2, 3});
  EXPECT_EQ(uninit.num_dimensions(), 2);
  EXPECT_EQ(uninit.dim(0), 2);
  EXPECT_EQ(uninit.dim(1), 3);
  EXPECT_EQ(uninit.num_elements(), 6);
}

TEST(ArrayTest, FillCtor) {
  Array<int> fullof7({1, 2, 3}, 7);

  EXPECT_EQ(fullof7.dim(0), 1);
  EXPECT_EQ(fullof7.dim(1), 2);
  EXPECT_EQ(fullof7.dim(2), 3);

  for (int64_t n0 = 0; n0 < fullof7.dim(0); ++n0) {
    for (int64_t n1 = 0; n1 < fullof7.dim(1); ++n1) {
      for (int64_t n2 = 0; n2 < fullof7.dim(2); ++n2) {
        EXPECT_EQ(fullof7(n0, n1, n2), 7);
      }
    }
  }
}

TEST(ArrayTest, InitializerListCtor) {
  Array<int> arr({{1, 2, 3}, {4, 5, 6}});

  EXPECT_EQ(arr.dim(0), 2);
  EXPECT_EQ(arr.dim(1), 3);

  EXPECT_EQ(arr(0, 0), 1);
  EXPECT_EQ(arr(0, 1), 2);
  EXPECT_EQ(arr(0, 2), 3);
  EXPECT_EQ(arr(1, 0), 4);
  EXPECT_EQ(arr(1, 1), 5);
  EXPECT_EQ(arr(1, 2), 6);
}

TEST(ArrayTest, SpanCtor) {
  Array<int> arr1d({3}, {10, 20, 30});
  EXPECT_EQ(arr1d.dim(0), 3);
  EXPECT_EQ(arr1d(0), 10);
  EXPECT_EQ(arr1d(1), 20);
  EXPECT_EQ(arr1d(2), 30);

  Array<int> arr2d({2, 3}, {1, 2, 3, 4, 5, 6});

  EXPECT_EQ(arr2d.dim(0), 2);
  EXPECT_EQ(arr2d.dim(1), 3);

  EXPECT_EQ(arr2d(0, 0), 1);
  EXPECT_EQ(arr2d(0, 1), 2);
  EXPECT_EQ(arr2d(0, 2), 3);
  EXPECT_EQ(arr2d(1, 0), 4);
  EXPECT_EQ(arr2d(1, 1), 5);
  EXPECT_EQ(arr2d(1, 2), 6);
}

TEST(ArrayTest, Transpose1DNoOp) {
  Array<int> arr({3});
  arr.FillWithMultiples(10);  // {0, 10, 20}

  ASSERT_EQ(arr.num_dimensions(), 1);
  ASSERT_EQ(arr.dim(0), 3);

  arr.TransposeDimensions({0});
  ASSERT_EQ(arr.num_dimensions(), 1);
  ASSERT_EQ(arr.dim(0), 3);
  EXPECT_EQ(arr(0), 0);
  EXPECT_EQ(arr(1), 10);
  EXPECT_EQ(arr(2), 20);
}

TEST(ArrayTest, Transpose2DNoOp) {
  Array<int> arr({{0, 10, 20}, {30, 40, 50}});
  ASSERT_EQ(arr.num_dimensions(), 2);
  ASSERT_EQ(arr.dim(0), 2);
  ASSERT_EQ(arr.dim(1), 3);

  arr.TransposeDimensions({0, 1});
  ASSERT_EQ(arr.num_dimensions(), 2);
  ASSERT_EQ(arr.dim(0), 2);
  ASSERT_EQ(arr.dim(1), 3);
  EXPECT_EQ(arr(0, 0), 0);
  EXPECT_EQ(arr(0, 1), 10);
  EXPECT_EQ(arr(0, 2), 20);
  EXPECT_EQ(arr(1, 0), 30);
  EXPECT_EQ(arr(1, 1), 40);
  EXPECT_EQ(arr(1, 2), 50);
}

TEST(ArrayTest, Transpose2DSwap) {
  Array<int> arr({{0, 10, 20}, {30, 40, 50}});
  ASSERT_EQ(arr.num_dimensions(), 2);
  ASSERT_EQ(arr.dim(0), 2);
  ASSERT_EQ(arr.dim(1), 3);

  arr.TransposeDimensions({1, 0});
  ASSERT_EQ(arr.num_dimensions(), 2);
  ASSERT_EQ(arr.dim(0), 3);
  ASSERT_EQ(arr.dim(1), 2);
  EXPECT_EQ(arr(0, 0), 0);
  EXPECT_EQ(arr(0, 1), 30);
  EXPECT_EQ(arr(1, 0), 10);
  EXPECT_EQ(arr(1, 1), 40);
  EXPECT_EQ(arr(2, 0), 20);
  EXPECT_EQ(arr(2, 1), 50);
}

TEST(ArrayTest, Transpose3DNoOp) {
  Array<int> arr({{{0, 10}, {20, 30}}, {{40, 50}, {60, 70}}});
  ASSERT_EQ(arr.num_dimensions(), 3);
  ASSERT_EQ(arr.dim(0), 2);
  ASSERT_EQ(arr.dim(1), 2);
  ASSERT_EQ(arr.dim(2), 2);

  arr.TransposeDimensions({0, 1, 2});
  ASSERT_EQ(arr.num_dimensions(), 3);
  ASSERT_EQ(arr.dim(0), 2);
  ASSERT_EQ(arr.dim(1), 2);
  ASSERT_EQ(arr.dim(2), 2);
  EXPECT_EQ(arr(0, 0, 0), 0);
  EXPECT_EQ(arr(0, 0, 1), 10);
  EXPECT_EQ(arr(0, 1, 0), 20);
  EXPECT_EQ(arr(0, 1, 1), 30);
  EXPECT_EQ(arr(1, 0, 0), 40);
  EXPECT_EQ(arr(1, 0, 1), 50);
  EXPECT_EQ(arr(1, 1, 0), 60);
  EXPECT_EQ(arr(1, 1, 1), 70);
}

TEST(ArrayTest, Transpose3DCyclic) {
  Array<int> arr({{{0, 10}, {20, 30}, {40, 50}},
                  {{60, 70}, {80, 90}, {100, 110}},
                  {{120, 130}, {140, 150}, {160, 170}},
                  {{180, 190}, {200, 210}, {220, 230}}});
  ASSERT_EQ(arr.num_dimensions(), 3);
  ASSERT_EQ(arr.dim(0), 4);
  ASSERT_EQ(arr.dim(1), 3);
  ASSERT_EQ(arr.dim(2), 2);
  Array<int> arr_before_transpose = arr;

  arr.TransposeDimensions({1, 2, 0});
  ASSERT_EQ(arr.num_dimensions(), 3);
  ASSERT_EQ(arr.dim(0), 3);
  ASSERT_EQ(arr.dim(1), 2);
  ASSERT_EQ(arr.dim(2), 4);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 4; ++k) {
        EXPECT_EQ(arr(i, j, k), arr_before_transpose(k, i, j));
      }
    }
  }
}

Array<int> Make4DArray() {
  Array<int> arr({2, 4, 8, 16});
  CHECK_EQ(arr.num_elements(), 1024);
  arr.FillWithMultiples(10);
  return arr;
}

TEST(ArrayTest, Transpose4DNoOp) {
  Array<int> arr1 = Make4DArray();
  Array<int> arr2 = arr1;
  arr2.TransposeDimensions({0, 1, 2, 3});
  ASSERT_EQ(arr2.num_dimensions(), 4);
  ASSERT_EQ(arr2.dim(0), 2);
  ASSERT_EQ(arr2.dim(1), 4);
  ASSERT_EQ(arr2.dim(2), 8);
  ASSERT_EQ(arr2.dim(3), 16);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 8; ++k) {
        for (int l = 0; l < 16; ++l) {
          EXPECT_EQ(arr1(i, j, k, l), arr2(i, j, k, l));
        }
      }
    }
  }
}

TEST(ArrayTest, Transpose4DCyclic) {
  Array<int> arr1 = Make4DArray();
  Array<int> arr2 = arr1;
  arr2.TransposeDimensions({1, 2, 3, 0});
  ASSERT_EQ(arr2.num_dimensions(), 4);
  ASSERT_EQ(arr2.dim(0), 4);
  ASSERT_EQ(arr2.dim(1), 8);
  ASSERT_EQ(arr2.dim(2), 16);
  ASSERT_EQ(arr2.dim(3), 2);
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 8; ++j) {
      for (int k = 0; k < 16; ++k) {
        for (int l = 0; l < 2; ++l) {
          EXPECT_EQ(arr2(i, j, k, l), arr1(l, i, j, k));
        }
      }
    }
  }
}

TEST(ArrayTest, Transpose4DSomePermutation) {
  Array<int> arr1 = Make4DArray();
  Array<int> arr2 = arr1;
  arr2.TransposeDimensions({3, 1, 0, 2});
  ASSERT_EQ(arr2.num_dimensions(), 4);
  ASSERT_EQ(arr2.dim(0), 16);
  ASSERT_EQ(arr2.dim(1), 4);
  ASSERT_EQ(arr2.dim(2), 2);
  ASSERT_EQ(arr2.dim(3), 8);
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 4; ++j) {
      for (int k = 0; k < 2; ++k) {
        for (int l = 0; l < 8; ++l) {
          EXPECT_EQ(arr2(i, j, k, l), arr1(k, j, l, i));
        }
      }
    }
  }
}

TEST(ArrayTest, Transpose1DEmpty) {
  Array<int> arr({0});

  ASSERT_EQ(arr.num_dimensions(), 1);
  ASSERT_EQ(arr.dim(0), 0);

  arr.TransposeDimensions({0});
  EXPECT_EQ(arr.num_dimensions(), 1);
  EXPECT_EQ(arr.dim(0), 0);
}

TEST(ArrayTest, Transpose2DEmpty) {
  Array<int> arr({0, 2});

  ASSERT_EQ(arr.num_dimensions(), 2);
  ASSERT_EQ(arr.dim(0), 0);
  ASSERT_EQ(arr.dim(1), 2);

  arr.TransposeDimensions({1, 0});
  EXPECT_EQ(arr.num_dimensions(), 2);
  EXPECT_EQ(arr.dim(0), 2);
  EXPECT_EQ(arr.dim(1), 0);
}

TEST(ArrayTest, Transpose3DEmpty) {
  Array<int> arr({0, 5, 7});

  ASSERT_EQ(arr.num_dimensions(), 3);
  ASSERT_EQ(arr.dim(0), 0);
  ASSERT_EQ(arr.dim(1), 5);
  ASSERT_EQ(arr.dim(2), 7);

  arr.TransposeDimensions({1, 2, 0});
  EXPECT_EQ(arr.num_dimensions(), 3);
  EXPECT_EQ(arr.dim(0), 5);
  EXPECT_EQ(arr.dim(1), 7);
  EXPECT_EQ(arr.dim(2), 0);
}

TEST(ArrayTest, InitializerListCtorHalf) {
  Array<Eigen::half> d2({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
  EXPECT_EQ(d2.dim(0), 2);
  EXPECT_EQ(d2.dim(1), 3);

  Array<Eigen::half> d3({{{1.0f}, {4.0f}}, {{1.0f}, {4.0f}}, {{1.0f}, {4.0f}}});
  EXPECT_EQ(d3.dim(0), 3);
  EXPECT_EQ(d3.dim(1), 2);
  EXPECT_EQ(d3.dim(2), 1);

  Array<Eigen::half> d4(
      {{{{1.0f}, {4.0f}}, {{1.0f}, {4.0f}}, {{1.0f}, {4.0f}}},
       {{{1.0f}, {4.0f}}, {{1.0f}, {4.0f}}, {{1.0f}, {4.0f}}}});
  EXPECT_EQ(d4.dim(0), 2);
  EXPECT_EQ(d4.dim(1), 3);
  EXPECT_EQ(d4.dim(2), 2);
  EXPECT_EQ(d4.dim(3), 1);
}

TEST(ArrayTest, IndexingReadWrite) {
  Array<int> arr({2, 3});

  EXPECT_EQ(arr(1, 1), 0);
  EXPECT_EQ(arr(1, 2), 0);
  arr(1, 1) = 51;
  arr(1, 2) = 61;
  EXPECT_EQ(arr(1, 1), 51);
  EXPECT_EQ(arr(1, 2), 61);
}

TEST(ArrayTest, DynamicIndexingReadWrite) {
  Array<int> arr({2, 3});

  std::vector<int64_t> index1 = {1, 1};
  std::vector<int64_t> index2 = {1, 2};
  EXPECT_EQ(arr(index1), 0);
  EXPECT_EQ(arr(index2), 0);
  arr(index1) = 51;
  arr(index2) = 61;
  EXPECT_EQ(arr(1, 1), 51);
  EXPECT_EQ(arr(1, 2), 61);
}

TEST(ArrayTest, IndexingReadWriteBool) {
  Array<bool> arr{{false, true, false}, {false, true, false}};

  EXPECT_EQ(arr(0, 1), true);
  EXPECT_EQ(arr(0, 2), false);
  arr(0, 1) = false;
  arr(0, 2) = true;
  EXPECT_EQ(arr(0, 1), false);
  EXPECT_EQ(arr(0, 2), true);
}

TEST(ArrayTest, Fill) {
  Array<int> fullof7({2, 3}, 7);
  for (int64_t n1 = 0; n1 < fullof7.dim(0); ++n1) {
    for (int64_t n2 = 0; n2 < fullof7.dim(1); ++n2) {
      EXPECT_EQ(fullof7(n1, n2), 7);
    }
  }

  fullof7.Fill(11);
  for (int64_t n1 = 0; n1 < fullof7.dim(0); ++n1) {
    for (int64_t n2 = 0; n2 < fullof7.dim(1); ++n2) {
      EXPECT_EQ(fullof7(n1, n2), 11);
    }
  }
}

template <typename T>
concept CanFillRandomUniform =
    requires(Array<T> arr, T v) { arr.FillRandomUniform(v, v); };

TEST(ArrayTest, FillRandomUniform) {
  static_assert(CanFillRandomUniform<int8_t>);
  static_assert(CanFillRandomUniform<float>);
  static_assert(!CanFillRandomUniform<std::string>);

  Array<int8_t> ints({64});
  ints.FillRandomUniform(-50, 50, /*seed=*/42);
  for (int8_t v : ints) {
    EXPECT_GE(v, -50);
    EXPECT_LE(v, 50);
  }

  Array<float> floats({64});
  floats.FillRandomUniform(0.0f, 1.0f, /*seed=*/42);
  bool has_fractional = false;
  for (float v : floats) {
    EXPECT_GE(v, 0.0f);
    EXPECT_LE(v, 1.0f);
    has_fractional |= (v > 0.0f && v < 1.0f);
  }
  EXPECT_TRUE(has_fractional);
}

TEST(ArrayTest, DataPointer) {
  Array<int> arr{{1, 2, 3}, {4, 5, 6}};
  EXPECT_EQ(arr.data()[0], 1);
}

TEST(ArrayTest, StringificationEmpty) {
  Array<int64_t> arr({}, 0);
  constexpr absl::string_view expected = "";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, Stringification1D) {
  Array<int64_t> arr({2}, 1);
  const std::string expected = R"([1, 1])";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, StringificationEmpty1D) {
  Array<int64_t> arr({0}, 0);
  constexpr absl::string_view expected = "[]";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, Stringification2D) {
  Array<int64_t> arr({2, 3}, 7);
  const std::string expected = "[[7, 7, 7],\n [7, 7, 7]]";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, StringificationEmpty2D) {
  Array<int64_t> arr({0, 0}, 0);
  constexpr absl::string_view expected = "[[]]";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, Stringification3D) {
  Array<int64_t> arr({2, 3, 4}, 5);
  const std::string expected = R"([[[5, 5, 5, 5],
  [5, 5, 5, 5],
  [5, 5, 5, 5]],
 [[5, 5, 5, 5],
  [5, 5, 5, 5],
  [5, 5, 5, 5]]])";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, StringificationEmpty3D) {
  Array<int64_t> arr({0, 0, 0}, 0);
  constexpr absl::string_view expected = "[[[]]]";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, Stringification3DOneZeroDim) {
  Array<int64_t> arr({1, 0, 2}, 0);
  constexpr absl::string_view expected = "[[[, ]]]";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, Each) {
  Array<int64_t> arr({2, 3, 4});
  arr.FillWithMultiples(1);

  int64_t each_count = 0, each_sum = 0;
  arr.Each([&](absl::Span<const int64_t> idx, int cell) {
    int64_t lin_idx = idx[0] * 12 + idx[1] * 4 + idx[2];
    EXPECT_EQ(lin_idx, cell);
    each_count++;
    each_sum += cell;
  });
  EXPECT_EQ(arr.num_elements(), each_count);
  EXPECT_EQ(arr.num_elements() * (arr.num_elements() - 1) / 2, each_sum);
}

TEST(ArrayTest, Slice) {
  Array<int64_t> arr({2, 4});
  arr.FillWithMultiples(1);

  Array<int64_t> identity_slice = arr.Slice({0, 0}, {2, 4});
  EXPECT_EQ(identity_slice.dimensions(), arr.dimensions());
  for (auto it1 = arr.begin(), it2 = identity_slice.begin(), e = arr.end();
       it1 != e; ++it1, ++it2) {
    EXPECT_EQ(*it1, *it2);
  }

  Array<int64_t> sub_slice = arr.Slice({1, 0}, {2, 2});
  EXPECT_EQ(sub_slice.dimensions(), (std::vector<int64_t>{1, 2}));
  const std::string expected = R"([[4, 5]])";
  EXPECT_EQ(expected, sub_slice.ToString());
}

TEST(ArrayTest, UpdateSlice) {
  Array<int64_t> arr({3, 4});
  arr.FillWithMultiples(1);

  Array<int64_t> sub_arr({2, 2});
  sub_arr.FillWithMultiples(3);

  arr.UpdateSlice(sub_arr, {1, 1});

  const std::string expected = R"([[0, 1, 2, 3],
 [4, 0, 3, 7],
 [8, 6, 9, 11]])";
  EXPECT_EQ(expected, arr.ToString());
}

TEST(ArrayTest, ReshapeWithLowerRank) {
  Array<int64_t> arr({1, 1, 24});
  EXPECT_EQ(arr.num_dimensions(), 3);
  // Reshape to 1D using a sub-span of its own dimensions.
  // The dropped dimensions are all 1, so the number of elements stays the same.
  // This triggers reallocation of sizes_ (3 -> 1) while new_dimensions aliases
  // it.
  arr.Reshape(arr.dimensions().subspan(2, 1));
  EXPECT_EQ(arr.num_dimensions(), 1);
  EXPECT_EQ(arr.dim(0), 24);
  EXPECT_EQ(arr.num_elements(), 24);
}

// 3 * 6148914691236517206 == 2^64 + 2, which wraps around to 2 in int64_t.
constexpr int64_t kWrapsToTwo = 6148914691236517206;

TEST(ArrayDeathTest, CtorRejectsOverflowingDims) {
  const std::vector<int64_t> dims = {3, kWrapsToTwo};
  EXPECT_DEATH(Array<int64_t> arr(dims),
               "Product of array dimensions overflows");
  EXPECT_DEATH(Array<int64_t> arr(dims, int64_t{0}),
               "Product of array dimensions overflows");
}

TEST(ArrayDeathTest, CtorRejectsOverflowingDimsWithZeroDim) {
  const std::vector<int64_t> dims = {0, 3, kWrapsToTwo};
  EXPECT_DEATH(Array<int64_t> arr(dims),
               "Product of array dimensions overflows");
}

TEST(ArrayDeathTest, CtorRejectsNegativeDims) {
  const std::vector<int64_t> dims = {-2, -3};
  EXPECT_DEATH(Array<int64_t> arr(dims),
               "Array dimensions must be non-negative");
}

TEST(ArrayDeathTest, ReshapeRejectsOverflowingDims) {
  Array<int64_t> arr({2});
  const std::vector<int64_t> new_dims = {3, kWrapsToTwo};
  EXPECT_DEATH(arr.Reshape(new_dims), "Product of array dimensions overflows");
}

TEST(ArrayDeathTest, FlattenedValuesCtorChecksCountBeforeAllocating) {
  // A mismatch must be detected without attempting an 8 EB allocation.
  const std::vector<int64_t> dims = {1000000000, 1000000000};
  const std::vector<int64_t> values = {0, 1};
  EXPECT_DEATH(Array<int64_t> arr(dims, absl::MakeConstSpan(values)),
               "Number of elements must match the product of array dimensions");
}

TEST(ArrayTest, CtorAcceptsZeroDimWithLargeDims) {
  const std::vector<int64_t> dims = {0, std::numeric_limits<int64_t>::max()};
  Array<int64_t> arr(dims);
  EXPECT_EQ(arr.num_elements(), 0);
  EXPECT_EQ(arr.dim(1), std::numeric_limits<int64_t>::max());
}

}  // namespace
}  // namespace xla
