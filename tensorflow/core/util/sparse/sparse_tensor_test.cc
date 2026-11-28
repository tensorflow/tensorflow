/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/util/sparse/sparse_tensor.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/strings/str_join.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/lib/random/simple_philox.h"
#include "tensorflow/core/lib/strings/str_util.h"
#include "tensorflow/core/platform/statusor.h"
#include "tensorflow/core/platform/test.h"
#include "tensorflow/core/platform/test_benchmark.h"
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "xla/tsl/protobuf/error_codes.pb.h"

namespace tensorflow {
namespace sparse {
namespace {

Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex>
GetSimpleIndexTensor(int N, const int NDIM) {
  Eigen::Tensor<int64_t, 2, Eigen::RowMajor, Eigen::DenseIndex> ix(N, NDIM);
  ix(0, 0) = 0;
  ix(0, 1) = 0;
  ix(0, 2) = 0;

  ix(1, 0) = 3;
  ix(1, 1) = 0;
  ix(1, 2) = 0;

  ix(2, 0) = 2;
  ix(2, 1) = 0;
  ix(2, 2) = 0;

  ix(3, 0) = 0;
  ix(3, 1) = 1;
  ix(3, 2) = 0;

  ix(4, 0) = 0;
  ix(4, 1) = 0;
  ix(4, 2) = 2;
  return ix;
}

TEST(SparseTensorTest, DimComparatorSorts) {
  int64_t N = 5;
  const int NDIM = 3;
  auto ix = GetSimpleIndexTensor(N, NDIM);
  TTypes<int64_t>::Matrix map(ix.data(), N, NDIM);

  std::vector<int64_t> sorting(N);
  for (std::size_t n = 0; n < N; ++n) sorting[n] = n;

  // new order should be: {0, 4, 3, 2, 1}
  std::vector<int64_t> order{0, 1, 2};
  std::vector<int64_t> shape{N, N, N};
  DimComparator sorter(map, order, shape);
  std::sort(sorting.begin(), sorting.end(), sorter);
  EXPECT_EQ(sorting, std::vector<int64_t>({0, 4, 3, 2, 1}));

  FixedDimComparator<3> sorter_fixed(map, order, shape);
  std::sort(sorting.begin(), sorting.end(), sorter_fixed);
  EXPECT_EQ(sorting, std::vector<int64_t>({0, 4, 3, 2, 1}));

  // new order should be: {0, 3, 2, 1, 4}
  std::vector<int64_t> order1{2, 0, 1};
  DimComparator sorter1(map, order1, shape);
  for (std::size_t n = 0; n < N; ++n) sorting[n] = n;
  std::sort(sorting.begin(), sorting.end(), sorter1);
  EXPECT_EQ(sorting, std::vector<int64_t>({0, 3, 2, 1, 4}));

  FixedDimComparator<3> sorter1_fixed(map, order1, shape);
  for (std::size_t n = 0; n < N; ++n) sorting[n] = n;
  std::sort(sorting.begin(), sorting.end(), sorter1_fixed);
  EXPECT_EQ(sorting, std::vector<int64_t>({0, 3, 2, 1, 4}));
}

TEST(SparseTensorTest, SparseTensorInvalidIndicesType) {
  int N = 5;
  const int NDIM = 3;
  Tensor ix(DT_INT32, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));
  SparseTensor result;

  EXPECT_EQ(SparseTensor::Create(ix, vals, TensorShape({10, 10, 10}), {0, 1, 2},
                                 &result)
                .code(),
            error::INVALID_ARGUMENT);
}

TEST(SparseTensorTest, SparseTensorInvalidIndicesShape) {
  int N = 5;
  const int NDIM = 3;
  Tensor ix(DT_INT64, TensorShape({N, NDIM, 1}));
  Tensor vals(DT_STRING, TensorShape({N}));
  SparseTensor result;

  EXPECT_EQ(SparseTensor::Create(ix, vals, TensorShape({10, 10, 10}), {0, 1, 2},
                                 &result)
                .code(),
            error::INVALID_ARGUMENT);
}

TEST(SparseTensorTest, SparseTensorInvalidValues) {
  int N = 5;
  const int NDIM = 3;
  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N, 1}));
  SparseTensor result;

  EXPECT_EQ(SparseTensor::Create(ix, vals, TensorShape({10, 10, 10}), {0, 1, 2},
                                 &result)
                .code(),
            error::INVALID_ARGUMENT);
}

TEST(SparseTensorTest, SparseTensorInvalidN) {
  int N = 5;
  const int NDIM = 3;
  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N - 1}));
  SparseTensor result;

  EXPECT_EQ(SparseTensor::Create(ix, vals, TensorShape({10, 10, 10}), {0, 1, 2},
                                 &result)
                .code(),
            error::INVALID_ARGUMENT);
}

TEST(SparseTensorTest, SparseTensorInvalidOrder) {
  int N = 5;
  const int NDIM = 3;
  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));
  SparseTensor result;

  EXPECT_EQ(
      SparseTensor::Create(ix, vals, TensorShape({10, 10, 10}), {0, 1}, &result)
          .code(),
      error::INVALID_ARGUMENT);
}
TEST(SparseTensorTest, SparseTensorInvalidShape) {
  int N = 5;
  const int NDIM = 3;
  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));
  SparseTensor result;

  EXPECT_EQ(
      SparseTensor::Create(ix, vals, TensorShape({10, 10}), {0, 1, 2}, &result)
          .code(),
      error::INVALID_ARGUMENT);
}

TEST(SparseTensorTest, SparseTensorConstruction) {
  int N = 5;
  const int NDIM = 3;
  auto ix_c = GetSimpleIndexTensor(N, NDIM);
  Eigen::Tensor<tstring, 1, Eigen::RowMajor> vals_c(N);
  vals_c(0) = "hi0";
  vals_c(1) = "hi1";
  vals_c(2) = "hi2";
  vals_c(3) = "hi3";
  vals_c(4) = "hi4";

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));

  auto ix_t = ix.matrix<int64_t>();
  auto vals_t = vals.vec<tstring>();
  vals_t = vals_c;
  ix_t = ix_c;

  TensorShape shape({10, 10, 10});
  std::vector<int64_t> order{0, 1, 2};
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));
  absl::Status st_indices_valid = st.IndicesValid();
  EXPECT_FALSE(st_indices_valid.ok());
  EXPECT_EQ(
      "indices[2] = [2,0,0] is out of order. "
      "Many sparse ops require sorted indices.\n"
      "    Use `tf.sparse.reorder` to create a correctly ordered copy."
      "\n\n",
      st_indices_valid.message());

  // Regardless of how order is updated; so long as there are no
  // duplicates, the resulting indices are valid.
  st.Reorder<tstring>({2, 0, 1});
  TF_EXPECT_OK(st.IndicesValid());
  EXPECT_EQ(vals_t(0), "hi0");
  EXPECT_EQ(vals_t(1), "hi3");
  EXPECT_EQ(vals_t(2), "hi2");
  EXPECT_EQ(vals_t(3), "hi1");
  EXPECT_EQ(vals_t(4), "hi4");

  ix_t = ix_c;
  vals_t = vals_c;
  st.Reorder<tstring>({0, 1, 2});
  TF_EXPECT_OK(st.IndicesValid());
  EXPECT_EQ(vals_t(0), "hi0");
  EXPECT_EQ(vals_t(1), "hi4");
  EXPECT_EQ(vals_t(2), "hi3");
  EXPECT_EQ(vals_t(3), "hi2");
  EXPECT_EQ(vals_t(4), "hi1");

  ix_t = ix_c;
  vals_t = vals_c;
  st.Reorder<tstring>({2, 1, 0});
  TF_EXPECT_OK(st.IndicesValid());
}

TEST(SparseTensorTest, EmptySparseTensorAllowed) {
  int N = 0;
  const int NDIM = 3;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));

  std::vector<int64_t> shape{10, 10, 10};
  std::vector<int64_t> order{0, 1, 2};
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));
  TF_EXPECT_OK(st.IndicesValid());
  EXPECT_EQ(st.order(), order);

  std::vector<int64_t> new_order{1, 0, 2};
  st.Reorder<tstring>(new_order);
  TF_EXPECT_OK(st.IndicesValid());
  EXPECT_EQ(st.order(), new_order);
}

TEST(SparseTensorTest, SortingWorksCorrectly) {
  int N = 30;
  const int NDIM = 4;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));
  TensorShape shape({1000, 1000, 1000, 1000});
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, &st));

  auto ix_t = ix.matrix<int64_t>();

  for (int n = 0; n < 100; ++n) {
    ix_t = ix_t.random(Eigen::internal::UniformRandomGenerator<int64_t>(n + 1));
    ix_t = ix_t.abs() % 1000;
    st.Reorder<tstring>({0, 1, 2, 3});
    TF_EXPECT_OK(st.IndicesValid());
    st.Reorder<tstring>({3, 2, 1, 0});
    TF_EXPECT_OK(st.IndicesValid());
    st.Reorder<tstring>({1, 0, 2, 3});
    TF_EXPECT_OK(st.IndicesValid());
    st.Reorder<tstring>({3, 0, 2, 1});
    TF_EXPECT_OK(st.IndicesValid());
  }
}

TEST(SparseTensorTest, ValidateIndicesFindsInvalid) {
  int N = 2;
  const int NDIM = 3;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));

  Eigen::Tensor<int64_t, 2, Eigen::RowMajor> ix_orig(N, NDIM);
  ix_orig(0, 0) = 0;
  ix_orig(0, 1) = 0;
  ix_orig(0, 2) = 0;

  ix_orig(1, 0) = 0;
  ix_orig(1, 1) = 0;
  ix_orig(1, 2) = 0;

  auto ix_t = ix.matrix<int64_t>();
  ix_t = ix_orig;

  TensorShape shape({10, 10, 10});
  std::vector<int64_t> order{0, 1, 2};
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));

  st.Reorder<tstring>(order);
  absl::Status st_indices_valid = st.IndicesValid();
  EXPECT_FALSE(st_indices_valid.ok());
  EXPECT_EQ("indices[1] = [0,0,0] is repeated", st_indices_valid.message());

  ix_orig(1, 2) = 1;
  ix_t = ix_orig;
  st.Reorder<tstring>(order);
  TF_EXPECT_OK(st.IndicesValid());  // second index now (0, 0, 1)

  ix_orig(0, 2) = 1;
  ix_t = ix_orig;
  st.Reorder<tstring>(order);
  st_indices_valid = st.IndicesValid();
  EXPECT_FALSE(st_indices_valid.ok());  // first index now (0, 0, 1)
  EXPECT_EQ("indices[1] = [0,0,1] is repeated", st_indices_valid.message());
}

TEST(SparseTensorTest, SparseTensorCheckBoundaries) {
  int N = 5;
  const int NDIM = 3;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));

  auto ix_t = GetSimpleIndexTensor(N, NDIM);

  ix.matrix<int64_t>() = ix_t;

  TensorShape shape({10, 10, 10});
  std::vector<int64_t> order{0, 1, 2};

  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));
  EXPECT_FALSE(st.IndicesValid().ok());

  st.Reorder<tstring>(order);
  TF_EXPECT_OK(st.IndicesValid());

  ix_t(0, 0) = 11;
  ix.matrix<int64_t>() = ix_t;
  st.Reorder<tstring>(order);
  absl::Status st_indices_valid = st.IndicesValid();
  EXPECT_FALSE(st_indices_valid.ok());
  // Error message references index 4 because of the call to Reorder.
  EXPECT_EQ("[11,0,0] is out of bounds: need 0 <= index < [10,10,10]",
            st_indices_valid.message().substr(13));

  ix_t(0, 0) = -1;
  ix.matrix<int64_t>() = ix_t;
  st.Reorder<tstring>(order);
  st_indices_valid = st.IndicesValid();
  EXPECT_FALSE(st_indices_valid.ok());
  EXPECT_EQ("[-1,0,0] is out of bounds: need 0 <= index < [10,10,10]",
            st_indices_valid.message().substr(13));

  ix_t(0, 0) = 0;
  ix.matrix<int64_t>() = ix_t;
  st.Reorder<tstring>(order);
  TF_EXPECT_OK(st.IndicesValid());
}

TEST(SparseTensorTest, SparseTensorToDenseTensor) {
  int N = 5;
  const int NDIM = 3;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));

  auto ix_t = GetSimpleIndexTensor(N, NDIM);
  auto vals_t = vals.vec<tstring>();

  ix.matrix<int64_t>() = ix_t;

  vals_t(0) = "hi0";
  vals_t(1) = "hi1";
  vals_t(2) = "hi2";
  vals_t(3) = "hi3";
  vals_t(4) = "hi4";

  TensorShape shape({4, 4, 5});
  std::vector<int64_t> order{0, 1, 2};
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));

  Tensor dense(DT_STRING, TensorShape({4, 4, 5}));
  st.ToDense<tstring>(&dense);

  auto dense_t = dense.tensor<tstring, 3>();
  Eigen::array<Eigen::DenseIndex, NDIM> ix_n;
  for (int n = 0; n < N; ++n) {
    for (int d = 0; d < NDIM; ++d) ix_n[d] = ix_t(n, d);
    EXPECT_EQ(dense_t(ix_n), vals_t(n));
  }

  // Spot checks on the others
  EXPECT_EQ(dense_t(0, 0, 1), "");
  EXPECT_EQ(dense_t(0, 0, 3), "");
  EXPECT_EQ(dense_t(3, 3, 3), "");
  EXPECT_EQ(dense_t(3, 3, 4), "");
}

TEST(SparseTensorTest, SparseTensorToLargerDenseTensor) {
  int N = 5;
  const int NDIM = 3;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));

  auto ix_t = GetSimpleIndexTensor(N, NDIM);
  auto vals_t = vals.vec<tstring>();

  ix.matrix<int64_t>() = ix_t;

  vals_t(0) = "hi0";
  vals_t(1) = "hi1";
  vals_t(2) = "hi2";
  vals_t(3) = "hi3";
  vals_t(4) = "hi4";

  TensorShape shape({4, 4, 5});
  std::vector<int64_t> order{0, 1, 2};
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));

  Tensor dense(DT_STRING, TensorShape({10, 10, 10}));
  st.ToDense<tstring>(&dense);

  auto dense_t = dense.tensor<tstring, 3>();
  Eigen::array<Eigen::DenseIndex, NDIM> ix_n;
  for (int n = 0; n < N; ++n) {
    for (int d = 0; d < NDIM; ++d) ix_n[d] = ix_t(n, d);
    EXPECT_EQ(dense_t(ix_n), vals_t(n));
  }

  // Spot checks on the others
  EXPECT_EQ(dense_t(0, 0, 1), "");
  EXPECT_EQ(dense_t(0, 0, 3), "");
  EXPECT_EQ(dense_t(3, 3, 3), "");
  EXPECT_EQ(dense_t(3, 3, 4), "");
  EXPECT_EQ(dense_t(9, 0, 0), "");
  EXPECT_EQ(dense_t(9, 0, 9), "");
  EXPECT_EQ(dense_t(9, 9, 9), "");
}

TEST(SparseTensorTest, SparseTensorGroup) {
  int N = 5;
  const int NDIM = 3;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_INT32, TensorShape({N}));

  auto ix_t = ix.matrix<int64_t>();
  auto vals_t = vals.vec<int32_t>();

  ix_t = GetSimpleIndexTensor(N, NDIM);

  vals_t(0) = 1;  // associated with ix (000)
  vals_t(1) = 2;  // associated with ix (300)
  vals_t(2) = 3;  // associated with ix (200)
  vals_t(3) = 4;  // associated with ix (010)
  vals_t(4) = 5;  // associated with ix (002)

  TensorShape shape({10, 10, 10});
  std::vector<int64_t> order{0, 1, 2};

  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));
  st.Reorder<int32_t>(order);

  std::vector<std::vector<int64_t> > groups;
  std::vector<TTypes<int64_t>::UnalignedConstMatrix> grouped_indices;
  std::vector<TTypes<int32_t>::UnalignedVec> grouped_values;

  // Group by index 0
  auto gi = st.group({0});

  // All the hard work is right here!
  for (const auto& g : gi) {
    groups.push_back(g.group());
    VLOG(1) << "Group: " << absl::StrJoin(g.group(), ",");
    VLOG(1) << "Indices: " << g.indices();
    VLOG(1) << "Values: " << g.values<int32_t>();

    grouped_indices.push_back(g.indices());
    grouped_values.push_back(g.values<int32_t>());
  }

  // Group by dimension 0, we have groups: 0--, 2--, 3--
  EXPECT_EQ(groups.size(), 3);
  EXPECT_EQ(groups[0], std::vector<int64_t>({0}));
  EXPECT_EQ(groups[1], std::vector<int64_t>({2}));
  EXPECT_EQ(groups[2], std::vector<int64_t>({3}));

  std::vector<Eigen::Tensor<int64_t, 2, Eigen::RowMajor> > expected_indices;
  std::vector<Eigen::Tensor<int32_t, 1, Eigen::RowMajor> > expected_vals;

  // First group: 000, 002, 010
  expected_indices.emplace_back(3, NDIM);  // 3 x 3 tensor
  expected_vals.emplace_back(3);           // 3 x 5 x 1 x 1 tensor
  expected_indices[0].setZero();
  expected_indices[0](1, 2) = 2;  // 002
  expected_indices[0](2, 1) = 1;  // 010
  expected_vals[0].setConstant(-1);
  expected_vals[0](0) = 1;  // val associated with ix 000
  expected_vals[0](1) = 5;  // val associated with ix 002
  expected_vals[0](2) = 4;  // val associated with ix 010

  // Second group: 200
  expected_indices.emplace_back(1, NDIM);
  expected_vals.emplace_back(1);
  expected_indices[1].setZero();
  expected_indices[1](0, 0) = 2;  // 200
  expected_vals[1](0) = 3;        // val associated with ix 200

  // Third group: 300
  expected_indices.emplace_back(1, NDIM);
  expected_vals.emplace_back(1);
  expected_indices[2].setZero();
  expected_indices[2](0, 0) = 3;  // 300
  expected_vals[2](0) = 2;        // val associated with ix 300

  for (std::size_t gix = 0; gix < groups.size(); ++gix) {
    // Compare indices
    auto gi_t = grouped_indices[gix];
    Eigen::Tensor<bool, 0, Eigen::RowMajor> eval =
        (gi_t == expected_indices[gix]).all();
    EXPECT_TRUE(eval()) << gix << " indices: " << gi_t << " vs. "
                        << expected_indices[gix];

    // Compare values
    auto gv_t = grouped_values[gix];
    eval = (gv_t == expected_vals[gix]).all();
    EXPECT_TRUE(eval()) << gix << " values: " << gv_t << " vs. "
                        << expected_vals[gix];
  }
}

TEST(SparseTensorTest, Concat) {
  int N = 5;
  const int NDIM = 3;

  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));

  auto ix_c = GetSimpleIndexTensor(N, NDIM);

  auto ix_t = ix.matrix<int64_t>();
  auto vals_t = vals.vec<tstring>();

  ix_t = ix_c;

  TensorShape shape({10, 10, 10});
  std::vector<int64_t> order{0, 1, 2};

  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));
  EXPECT_FALSE(st.IndicesValid().ok());
  st.Reorder<tstring>(order);
  TF_EXPECT_OK(st.IndicesValid());

  SparseTensor concatted = SparseTensor::Concat<tstring>({st, st, st, st});
  EXPECT_EQ(concatted.order(), st.order());
  absl::InlinedVector<int64_t, 8UL> expected_shape{40, 10, 10};
  EXPECT_EQ(concatted.shape(), expected_shape);
  EXPECT_EQ(concatted.num_entries(), 4 * N);
  TF_EXPECT_OK(concatted.IndicesValid());

  auto conc_ix_t = concatted.indices().matrix<int64_t>();
  auto conc_vals_t = concatted.values().vec<tstring>();

  for (int n = 0; n < 4; ++n) {
    for (int i = 0; i < N; ++i) {
      // Dimensions match except the primary dim, which is offset by
      // shape[order[0]]
      EXPECT_EQ(conc_ix_t(n * N + i, 0), 10 * n + ix_t(i, 0));
      EXPECT_EQ(conc_ix_t(n * N + i, 1), ix_t(i, 1));
      EXPECT_EQ(conc_ix_t(n * N + i, 1), ix_t(i, 1));

      // Values match
      EXPECT_EQ(conc_vals_t(n * N + i), vals_t(i));
    }
  }

  // Concat works if non-primary ix is out of order, but output order
  // is not defined
  SparseTensor st_ooo;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, {0, 2, 1},
                                    &st_ooo));  // non-primary ix OOO
  SparseTensor conc_ooo = SparseTensor::Concat<tstring>({st, st, st, st_ooo});
  std::vector<int64_t> expected_ooo{-1, -1, -1};
  EXPECT_EQ(conc_ooo.order(), expected_ooo);
  EXPECT_EQ(conc_ooo.shape(), expected_shape);
  EXPECT_EQ(conc_ooo.num_entries(), 4 * N);
}

TEST(SparseTensorTest, ConcatEmptyN) {
  constexpr int N = 0;
  constexpr int NDIM = 2;
  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));
  TensorShape shape({10, 10});
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, {0, 1}, &st));

  SparseTensor concatted = SparseTensor::Concat<tstring>({st, st, st});

  EXPECT_EQ(concatted.num_entries(), 0);
}

// TODO(ebrevdo): ReduceToDense(R={dim1,dim2,...}, reduce_fn, &output)
// reduce_fn sees slices of resorted values based on generator (dim: DDIMS), and
// slices of resorted indices on generator.

TEST(SparseTensorTest, Split) {
  const int N = 4;
  const int DIM = 2;

  Tensor ids(DT_INT64, TensorShape({N, DIM}));
  Tensor vals(DT_INT64, TensorShape({N}));

  ids.matrix<int64_t>()(0, 0) = 0;
  ids.matrix<int64_t>()(0, 1) = 0;
  ids.matrix<int64_t>()(1, 0) = 1;
  ids.matrix<int64_t>()(1, 1) = 1;
  ids.matrix<int64_t>()(2, 0) = 1;
  ids.matrix<int64_t>()(2, 1) = 2;
  ids.matrix<int64_t>()(3, 0) = 3;
  ids.matrix<int64_t>()(3, 1) = 0;

  vals.vec<int64_t>()(0) = 1;
  vals.vec<int64_t>()(1) = 2;
  vals.vec<int64_t>()(2) = 3;
  vals.vec<int64_t>()(3) = 4;

  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ids, vals, TensorShape({4, 3}), &st));

  std::vector<SparseTensor> st_list;
  TF_ASSERT_OK(SparseTensor::Split<int64_t>(st, 0, 2, &st_list));

  EXPECT_EQ(st_list.size(), 2);
  auto expected_shape = absl::InlinedVector<int64_t, 8UL>{2, 3};

  EXPECT_EQ(st_list[0].shape(), expected_shape);
  EXPECT_EQ(st_list[0].values().NumElements(), 3);
  EXPECT_EQ(st_list[0].values().vec<int64_t>()(0), 1);
  EXPECT_EQ(st_list[0].values().vec<int64_t>()(1), 2);
  EXPECT_EQ(st_list[0].values().vec<int64_t>()(2), 3);
  EXPECT_EQ(st_list[0].indices().NumElements(), 6);
  EXPECT_EQ(st_list[0].indices().matrix<int64_t>()(0, 0), 0);
  EXPECT_EQ(st_list[0].indices().matrix<int64_t>()(0, 1), 0);
  EXPECT_EQ(st_list[0].indices().matrix<int64_t>()(1, 0), 1);
  EXPECT_EQ(st_list[0].indices().matrix<int64_t>()(1, 1), 1);
  EXPECT_EQ(st_list[0].indices().matrix<int64_t>()(2, 0), 1);
  EXPECT_EQ(st_list[0].indices().matrix<int64_t>()(2, 1), 2);

  EXPECT_EQ(st_list[1].shape(), expected_shape);
  EXPECT_EQ(st_list[1].values().NumElements(), 1);
  EXPECT_EQ(st_list[1].values().vec<int64_t>()(0), 4);
  EXPECT_EQ(st_list[1].indices().NumElements(), 2);
  EXPECT_EQ(st_list[1].indices().matrix<int64_t>()(0, 0), 1);
  EXPECT_EQ(st_list[1].indices().matrix<int64_t>()(0, 1), 0);
}

TEST(SparseTensorTest, Slice) {
  const int N = 4;
  const int DIM = 2;

  Tensor ids(DT_INT64, TensorShape({N, DIM}));
  Tensor vals(DT_INT64, TensorShape({N}));

  ids.matrix<int64_t>()(0, 0) = 0;
  ids.matrix<int64_t>()(0, 1) = 0;
  ids.matrix<int64_t>()(1, 0) = 1;
  ids.matrix<int64_t>()(1, 1) = 1;
  ids.matrix<int64_t>()(2, 0) = 1;
  ids.matrix<int64_t>()(2, 1) = 2;
  ids.matrix<int64_t>()(3, 0) = 3;
  ids.matrix<int64_t>()(3, 1) = 0;

  vals.vec<int64_t>()(0) = 1;
  vals.vec<int64_t>()(1) = 2;
  vals.vec<int64_t>()(2) = 3;
  vals.vec<int64_t>()(3) = 4;

  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ids, vals, TensorShape({4, 3}), &st));

  std::vector<int64_t> start(2, 0);
  std::vector<int64_t> size(2);
  size[0] = 2;
  size[1] = 3;

  TF_ASSERT_OK_AND_ASSIGN(SparseTensor slice,
                          SparseTensor::Slice<int64_t>(st, start, size));

  EXPECT_EQ(TensorShape(slice.shape()), TensorShape({2, 3}));
  EXPECT_EQ(slice.values().NumElements(), 3);
  EXPECT_EQ(slice.values().vec<int64_t>()(0), 1);
  EXPECT_EQ(slice.values().vec<int64_t>()(1), 2);
  EXPECT_EQ(slice.values().vec<int64_t>()(2), 3);
  EXPECT_EQ(slice.indices().NumElements(), 6);
  EXPECT_EQ(slice.indices().matrix<int64_t>()(0, 0), 0);
  EXPECT_EQ(slice.indices().matrix<int64_t>()(0, 1), 0);
  EXPECT_EQ(slice.indices().matrix<int64_t>()(1, 0), 1);
  EXPECT_EQ(slice.indices().matrix<int64_t>()(1, 1), 1);
  EXPECT_EQ(slice.indices().matrix<int64_t>()(2, 0), 1);
  EXPECT_EQ(slice.indices().matrix<int64_t>()(2, 1), 2);
}

TEST(SparseTensorTest, SliceReducesOutputDimension) {
  const int num_rows = 2;
  const int num_columns = 2;

  Tensor ids(DT_INT64, TensorShape({num_rows, num_columns}));
  ids.matrix<int64_t>()(0, 0) = 0;
  ids.matrix<int64_t>()(0, 1) = 0;
  ids.matrix<int64_t>()(1, 0) = 1;
  ids.matrix<int64_t>()(1, 1) = 1;

  Tensor vals(DT_INT64, TensorShape({2}));
  vals.vec<int64_t>()(0) = 1;
  vals.vec<int64_t>()(1) = 2;

  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ids, vals,
                                    TensorShape({num_rows, num_columns}), &st));

  TF_ASSERT_OK_AND_ASSIGN(
      SparseTensor slice,
      SparseTensor::Slice<int64_t>(st, {num_rows + 1, 1}, {1, num_columns}));
  EXPECT_EQ(TensorShape(slice.shape()), TensorShape({0, 1}));
}

TEST(SparseTensorTest, Dim0SparseTensorToDenseTensor) {
  Tensor ix(DT_INT64, TensorShape({1, 0}));
  Tensor vals(DT_INT32, TensorShape({1}));
  vals.scalar<int32_t>()() = 5;

  TensorShape shape({});
  SparseTensor st;
  TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, &st));

  Tensor dense(DT_INT32, TensorShape({}));
  st.ToDense<int32_t>(&dense);

  EXPECT_EQ(dense.scalar<int32_t>()(), 5);
}

TEST(SparseTensorTest, ValidMatrix32BitFastPathControl) {
  Tensor ix(DT_INT64, TensorShape({2, 2}));
  Tensor vals(DT_INT32, TensorShape({2}));
  ix.matrix<int64_t>()(0, 0) = 0;
  ix.matrix<int64_t>()(0, 1) = 1;
  ix.matrix<int64_t>()(1, 0) = 2;
  ix.matrix<int64_t>()(1, 1) = 3;
  vals.vec<int32_t>()(0) = 11;
  vals.vec<int32_t>()(1) = 22;

  SparseTensor st;
  TF_ASSERT_OK(
      SparseTensor::Create(ix, vals, TensorShape({4, 5}), {0, 1}, &st));
  TF_EXPECT_OK(st.IndicesValid());

  Tensor dense(DT_INT32, TensorShape({4, 5}));
  ASSERT_TRUE(st.ToDense<int32_t>(&dense));
  EXPECT_EQ(dense.matrix<int32_t>()(0, 1), 11);
  EXPECT_EQ(dense.matrix<int32_t>()(2, 3), 22);

  const int64_t kMax32 = std::numeric_limits<int32_t>::max();
  Tensor ix_max(DT_INT64, TensorShape({4, 2}));
  Tensor vals_max(DT_INT32, TensorShape({4}));
  ix_max.matrix<int64_t>()(0, 0) = 0;
  ix_max.matrix<int64_t>()(0, 1) = 0;
  ix_max.matrix<int64_t>()(1, 0) = 0;
  ix_max.matrix<int64_t>()(1, 1) = kMax32 - 1;
  ix_max.matrix<int64_t>()(2, 0) = kMax32 - 1;
  ix_max.matrix<int64_t>()(2, 1) = 0;
  ix_max.matrix<int64_t>()(3, 0) = kMax32 - 1;
  ix_max.matrix<int64_t>()(3, 1) = kMax32 - 1;
  for (int i = 0; i < 4; ++i) vals_max.vec<int32_t>()(i) = i + 1;

  SparseTensor st_max;
  TF_ASSERT_OK(SparseTensor::Create(ix_max, vals_max,
                                    SparseTensor::VarDimArray{kMax32, kMax32},
                                    {0, 1}, &st_max));
  TF_EXPECT_OK(st_max.IndicesValid());

  // 1-D vector fast-path benign control (including INT64_MAX boundary).
  const int64_t kMax64 = std::numeric_limits<int64_t>::max();
  Tensor ix1(DT_INT64, TensorShape({2, 1}));
  Tensor vals1(DT_INT32, TensorShape({2}));
  ix1.matrix<int64_t>()(0, 0) = 0;
  ix1.matrix<int64_t>()(1, 0) = kMax64 - 1;
  vals1.vec<int32_t>()(0) = 1;
  vals1.vec<int32_t>()(1) = 2;
  SparseTensor st1;
  TF_ASSERT_OK(SparseTensor::Create(
      ix1, vals1, SparseTensor::VarDimArray{kMax64}, {0}, &st1));
  TF_EXPECT_OK(st1.IndicesValid());

  // Empty 2-D matrix with zero dimensions and valid non-standard-order 2-D.
  Tensor ix_empty(DT_INT64, TensorShape({0, 2}));
  Tensor vals_empty(DT_INT32, TensorShape({0}));
  SparseTensor st_empty;
  TF_ASSERT_OK(SparseTensor::Create(ix_empty, vals_empty, TensorShape({0, 0}),
                                    {0, 1}, &st_empty));
  TF_EXPECT_OK(st_empty.IndicesValid());

  Tensor ix_colmajor(DT_INT64, TensorShape({2, 2}));
  Tensor vals_colmajor(DT_INT32, TensorShape({2}));
  ix_colmajor.matrix<int64_t>()(0, 0) = 5;
  ix_colmajor.matrix<int64_t>()(0, 1) = 0;
  ix_colmajor.matrix<int64_t>()(1, 0) = 1;
  ix_colmajor.matrix<int64_t>()(1, 1) = 2;
  vals_colmajor.vec<int32_t>()(0) = 7;
  vals_colmajor.vec<int32_t>()(1) = 8;
  SparseTensor st_colmajor;
  TF_ASSERT_OK(SparseTensor::Create(
      ix_colmajor, vals_colmajor, TensorShape({10, 10}), {1, 0}, &st_colmajor));
  TF_EXPECT_OK(st_colmajor.IndicesValid());
}

TEST(SparseTensorTest, InvalidMatrix32BitFastPathOverflowAndBoundsRejected) {
  struct RowCol {
    int64_t row;
    int64_t col;
  };
  const int64_t kMin32 = std::numeric_limits<int32_t>::min();
  const int64_t kMax32 = std::numeric_limits<int32_t>::max();
  const RowCol cases[] = {
      {kMin32, -858993345LL},
      {kMin32, -1LL},
      {kMin32, kMin32},
      {-1LL, 0LL},
      {0LL, -1LL},
      {1LL << 31, 1LL << 31},
      {0LL, 1LL << 31},
      {1LL << 32, 0LL},
      {0LL, 1LL << 32},
      {kMax32, 0LL},
      {0LL, kMax32},
      {10LL, 0LL},
      {0LL, 10LL},
  };
  for (const RowCol& rc : cases) {
    Tensor ix(DT_INT64, TensorShape({1, 2}));
    Tensor vals(DT_INT32, TensorShape({1}));
    ix.matrix<int64_t>()(0, 0) = rc.row;
    ix.matrix<int64_t>()(0, 1) = rc.col;
    vals.vec<int32_t>()(0) = 1;

    SparseTensor st;
    TF_ASSERT_OK(
        SparseTensor::Create(ix, vals, TensorShape({10, 10}), {0, 1}, &st));
    absl::Status status = st.IndicesValid();
    EXPECT_TRUE(absl::IsInvalidArgument(status));
    EXPECT_NE(status.message().find("is out of bounds"), std::string::npos);
  }

  // Out-of-order and repeated entries in the 32-bit matrix fast path.
  Tensor ix_ooo(DT_INT64, TensorShape({2, 2}));
  Tensor vals_ooo(DT_INT32, TensorShape({2}));
  ix_ooo.matrix<int64_t>()(0, 0) = 1;
  ix_ooo.matrix<int64_t>()(0, 1) = 0;
  ix_ooo.matrix<int64_t>()(1, 0) = 0;
  ix_ooo.matrix<int64_t>()(1, 1) = 1;
  vals_ooo.vec<int32_t>()(0) = 1;
  vals_ooo.vec<int32_t>()(1) = 2;
  SparseTensor st_ooo;
  TF_ASSERT_OK(SparseTensor::Create(ix_ooo, vals_ooo, TensorShape({10, 10}),
                                    {0, 1}, &st_ooo));
  absl::Status status_ooo = st_ooo.IndicesValid();
  EXPECT_TRUE(absl::IsInvalidArgument(status_ooo));
  EXPECT_NE(status_ooo.message().find("is out of order"), std::string::npos);

  Tensor ix_dup(DT_INT64, TensorShape({2, 2}));
  Tensor vals_dup(DT_INT32, TensorShape({2}));
  ix_dup.matrix<int64_t>()(0, 0) = 0;
  ix_dup.matrix<int64_t>()(0, 1) = 1;
  ix_dup.matrix<int64_t>()(1, 0) = 0;
  ix_dup.matrix<int64_t>()(1, 1) = 1;
  vals_dup.vec<int32_t>()(0) = 1;
  vals_dup.vec<int32_t>()(1) = 2;
  SparseTensor st_dup;
  TF_ASSERT_OK(SparseTensor::Create(ix_dup, vals_dup, TensorShape({10, 10}),
                                    {0, 1}, &st_dup));
  absl::Status status_dup = st_dup.IndicesValid();
  EXPECT_TRUE(absl::IsInvalidArgument(status_dup));
  EXPECT_NE(status_dup.message().find("is repeated"), std::string::npos);
}

TEST(SparseTensorTest, InvalidIndicesHelperExtremeInt64DiffRejected) {
  const int64_t kMin64 = std::numeric_limits<int64_t>::min();
  const int64_t kMax64 = std::numeric_limits<int64_t>::max();

  // 2-D fast-path fallthrough into IndicesValidHelper<true> (negative and
  // positive subtraction overflow directions).
  for (const std::pair<int64_t, int64_t>& pair :
       std::vector<std::pair<int64_t, int64_t>>{{1, kMin64}, {-1, kMax64}}) {
    Tensor ix(DT_INT64, TensorShape({2, 2}));
    Tensor vals(DT_INT32, TensorShape({2}));
    ix.matrix<int64_t>()(0, 0) = pair.first;
    ix.matrix<int64_t>()(0, 1) = 0;
    ix.matrix<int64_t>()(1, 0) = pair.second;
    ix.matrix<int64_t>()(1, 1) = 0;
    vals.vec<int32_t>()(0) = 1;
    vals.vec<int32_t>()(1) = 2;

    SparseTensor st;
    TF_ASSERT_OK(
        SparseTensor::Create(ix, vals, TensorShape({10, 10}), {0, 1}, &st));
    absl::Status status = st.IndicesValid();
    EXPECT_TRUE(absl::IsInvalidArgument(status));
    EXPECT_NE(status.message().find("is out of bounds"), std::string::npos);
  }

  // 3-D IndicesValidHelper<true> in both overflow directions.
  for (const std::pair<int64_t, int64_t>& pair :
       std::vector<std::pair<int64_t, int64_t>>{{1, kMin64}, {-1, kMax64}}) {
    Tensor ix3(DT_INT64, TensorShape({2, 3}));
    Tensor vals3(DT_INT32, TensorShape({2}));
    ix3.matrix<int64_t>()(0, 0) = 0;
    ix3.matrix<int64_t>()(0, 1) = pair.first;
    ix3.matrix<int64_t>()(0, 2) = 0;
    ix3.matrix<int64_t>()(1, 0) = 0;
    ix3.matrix<int64_t>()(1, 1) = pair.second;
    ix3.matrix<int64_t>()(1, 2) = 0;
    vals3.vec<int32_t>()(0) = 1;
    vals3.vec<int32_t>()(1) = 2;

    SparseTensor st3;
    TF_ASSERT_OK(SparseTensor::Create(ix3, vals3, TensorShape({10, 10, 10}),
                                      {0, 1, 2}, &st3));
    absl::Status status3 = st3.IndicesValid();
    EXPECT_TRUE(absl::IsInvalidArgument(status3));
    EXPECT_NE(status3.message().find("is out of bounds"), std::string::npos);
  }

  // Non-standard-order IndicesValidHelper<false> in both overflow directions.
  for (const std::pair<int64_t, int64_t>& pair :
       std::vector<std::pair<int64_t, int64_t>>{{2, kMin64}, {-2, kMax64}}) {
    Tensor ix_nonstd(DT_INT64, TensorShape({2, 2}));
    Tensor vals_nonstd(DT_INT32, TensorShape({2}));
    ix_nonstd.matrix<int64_t>()(0, 0) = 0;
    ix_nonstd.matrix<int64_t>()(0, 1) = pair.first;
    ix_nonstd.matrix<int64_t>()(1, 0) = 0;
    ix_nonstd.matrix<int64_t>()(1, 1) = pair.second;
    vals_nonstd.vec<int32_t>()(0) = 1;
    vals_nonstd.vec<int32_t>()(1) = 2;

    SparseTensor st_nonstd;
    TF_ASSERT_OK(SparseTensor::Create(
        ix_nonstd, vals_nonstd, TensorShape({10, 10}), {1, 0}, &st_nonstd));
    absl::Status status_nonstd = st_nonstd.IndicesValid();
    EXPECT_TRUE(absl::IsInvalidArgument(status_nonstd));
    EXPECT_NE(status_nonstd.message().find("is out of bounds"),
              std::string::npos);
  }
}

TEST(SparseTensorTest, InvalidNegativeVarDimShapeRejected) {
  const int64_t kTruncatingNegDim = -4294967286LL;  // low 32 bits == 10
  for (const auto& neg_shape : std::vector<std::vector<int64_t>>{
           {kTruncatingNegDim, 10}, {10, kTruncatingNegDim}}) {
    // Non-empty 2-D matrix with a negative dimension truncating to +10.
    Tensor ix(DT_INT64, TensorShape({1, 2}));
    Tensor vals(DT_INT32, TensorShape({1}));
    ix.matrix<int64_t>()(0, 0) = 0;
    ix.matrix<int64_t>()(0, 1) = 0;
    vals.vec<int32_t>()(0) = 1;

    SparseTensor st;
    TF_ASSERT_OK(SparseTensor::Create(
        ix, vals, SparseTensor::VarDimArray(neg_shape), {0, 1}, &st));
    absl::Status status = st.IndicesValid();
    EXPECT_TRUE(absl::IsInvalidArgument(status));
    EXPECT_NE(status.message().find("non-negative"), std::string::npos);

    // Empty 2-D matrix with a negative dimension must also be rejected.
    Tensor ix_empty(DT_INT64, TensorShape({0, 2}));
    Tensor vals_empty(DT_INT32, TensorShape({0}));
    SparseTensor st_empty;
    TF_ASSERT_OK(SparseTensor::Create(ix_empty, vals_empty,
                                      SparseTensor::VarDimArray(neg_shape),
                                      {0, 1}, &st_empty));
    absl::Status empty_status = st_empty.IndicesValid();
    EXPECT_TRUE(absl::IsInvalidArgument(empty_status));
    EXPECT_NE(empty_status.message().find("non-negative"), std::string::npos);
  }

  // Empty 1-D and 3-D tensors with negative VarDimArray shapes.
  Tensor ix1(DT_INT64, TensorShape({0, 1}));
  Tensor vals1(DT_INT32, TensorShape({0}));
  SparseTensor st1;
  TF_ASSERT_OK(SparseTensor::Create(ix1, vals1, SparseTensor::VarDimArray{-1LL},
                                    {0}, &st1));
  absl::Status status1 = st1.IndicesValid();
  EXPECT_TRUE(absl::IsInvalidArgument(status1));
  EXPECT_NE(status1.message().find("non-negative"), std::string::npos);

  Tensor ix3(DT_INT64, TensorShape({0, 3}));
  Tensor vals3(DT_INT32, TensorShape({0}));
  SparseTensor st3;
  TF_ASSERT_OK(SparseTensor::Create(
      ix3, vals3, SparseTensor::VarDimArray{4, -1LL, 4}, {0, 1, 2}, &st3));
  absl::Status status3 = st3.IndicesValid();
  EXPECT_TRUE(absl::IsInvalidArgument(status3));
  EXPECT_NE(status3.message().find("non-negative"), std::string::npos);
}

TEST(SparseTensorTest, InvalidOrderRejected) {
  // 1-D tensor without provided order must return FailedPreconditionError, not
  // bypass order validation via IndicesValidVectorFastPath.
  Tensor ix1(DT_INT64, TensorShape({2, 1}));
  Tensor vals1(DT_INT32, TensorShape({2}));
  ix1.matrix<int64_t>()(0, 0) = 0;
  ix1.matrix<int64_t>()(1, 0) = 1;
  vals1.vec<int32_t>()(0) = 1;
  vals1.vec<int32_t>()(1) = 2;

  SparseTensor st1_unordered;
  TF_ASSERT_OK(
      SparseTensor::Create(ix1, vals1, TensorShape({10}), &st1_unordered));
  absl::Status status1_unordered = st1_unordered.IndicesValid();
  EXPECT_TRUE(absl::IsFailedPrecondition(status1_unordered));
  EXPECT_NE(status1_unordered.message().find("Order was not provided"),
            std::string::npos);

  // 1-D tensor with out-of-range order dimension.
  SparseTensor st1_oob;
  TF_ASSERT_OK(
      SparseTensor::Create(ix1, vals1, TensorShape({10}), {1}, &st1_oob));
  absl::Status status1_oob = st1_oob.IndicesValid();
  EXPECT_TRUE(absl::IsInvalidArgument(status1_oob));
  EXPECT_NE(status1_oob.message().find("permutation"), std::string::npos);

  // 2-D tensors with out-of-range, 32-bit-truncating, or duplicate order dims.
  Tensor ix2(DT_INT64, TensorShape({2, 2}));
  Tensor vals2(DT_INT32, TensorShape({2}));
  ix2.matrix<int64_t>()(0, 0) = 0;
  ix2.matrix<int64_t>()(0, 1) = 0;
  ix2.matrix<int64_t>()(1, 0) = 0;
  ix2.matrix<int64_t>()(1, 1) = 1;
  vals2.vec<int32_t>()(0) = 1;
  vals2.vec<int32_t>()(1) = 2;

  for (const std::vector<int64_t>& bad_order :
       std::vector<std::vector<int64_t>>{
           {0, 2}, {2, 0}, {0, 1LL << 32}, {0, 0}, {1, 1}}) {
    SparseTensor st2;
    TF_ASSERT_OK(SparseTensor::Create(ix2, vals2, TensorShape({10, 10}),
                                      bad_order, &st2));
    absl::Status status2 = st2.IndicesValid();
    EXPECT_TRUE(absl::IsInvalidArgument(status2));
    EXPECT_NE(status2.message().find("permutation"), std::string::npos);
  }
}

TEST(SparseTensorTest, DefaultConstructedAndMalformedCreateRejected) {
  // Default-constructed SparseTensor has uninitialized/non-matrix ix_.
  SparseTensor default_st;
  absl::Status default_status = default_st.IndicesValid();
  EXPECT_TRUE(absl::IsInvalidArgument(default_status));
  EXPECT_NE(default_status.message().find("metadata are invalid"),
            std::string::npos);

  // 0-D scalar indices tensor must be rejected before reading dim_size(0).
  Tensor scalar_ix(DT_INT64, TensorShape({}));
  Tensor empty_vals(DT_INT32, TensorShape({0}));
  SparseTensor out_st;
  absl::Status scalar_status =
      SparseTensor::Create(scalar_ix, empty_vals, TensorShape({}), {}, &out_st);
  EXPECT_TRUE(absl::IsInvalidArgument(scalar_status));
  EXPECT_NE(scalar_status.message().find("indices must be a matrix"),
            std::string::npos);

  // Zero-row indices matrix with rank exceeding int max (truncates to 0 in
  // 32-bit int) must be rejected instead of succeeding as rank 0.
  Tensor huge_rank_ix(DT_INT64, TensorShape({0, 1LL << 32}));
  absl::Status huge_rank_status = SparseTensor::Create(
      huge_rank_ix, empty_vals, TensorShape({}), {}, &out_st);
  EXPECT_TRUE(absl::IsInvalidArgument(huge_rank_status));
  EXPECT_NE(huge_rank_status.message().find("exceeds int max"),
            std::string::npos);
}

static void BM_SparseReorderFloat(::testing::benchmark::State& state) {
  int N32 = state.range(0);
  int NDIM32 = state.range(1);
  random::PhiloxRandom philox(301, 17);
  random::SimplePhilox rnd(&philox);
  const int64_t NDIM = static_cast<int64_t>(NDIM32);
  const int64_t N = static_cast<int64_t>(N32);
  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_FLOAT, TensorShape({N}));
  TensorShape shape;
  std::vector<int64_t> order;
  for (int d = 0; d < NDIM32; ++d) {
    shape.AddDim(1000);
    order.push_back(d);
  }
  std::vector<int64_t> reorder;
  reorder.push_back(1);
  reorder.push_back(0);
  for (int d = 2; d < NDIM32; ++d) {
    reorder.push_back(d);
  }
  auto ix_t = ix.matrix<int64_t>();

  for (auto s : state) {
    state.PauseTiming();
    for (int64_t i = 0; i < N; ++i) {
      for (int d = 0; d < NDIM32; ++d) {
        ix_t(i, d) = rnd.Rand64() % 1000;
      }
    }
    SparseTensor st;
    TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));

    state.ResumeTiming();
    st.Reorder<float>(reorder);
  }
}

static void BM_SparseReorderString(::testing::benchmark::State& state) {
  int N32 = state.range(0);
  int NDIM32 = state.range(1);
  random::PhiloxRandom philox(301, 17);
  random::SimplePhilox rnd(&philox);
  const int64_t NDIM = static_cast<int64_t>(NDIM32);
  const int64_t N = static_cast<int64_t>(N32);
  Tensor ix(DT_INT64, TensorShape({N, NDIM}));
  Tensor vals(DT_STRING, TensorShape({N}));
  TensorShape shape;
  std::vector<int64_t> order;
  auto ix_t = ix.matrix<int64_t>();
  auto vals_t = vals.vec<tstring>();
  for (int i = 0; i < N32; ++i) {
    int len = rnd.Rand32() % 1000;
    vals_t(i).resize(len);
  }
  for (int d = 0; d < NDIM32; ++d) {
    shape.AddDim(1000);
    order.push_back(d);
  }
  std::vector<int64_t> reorder;
  reorder.push_back(1);
  reorder.push_back(0);
  for (int d = 2; d < NDIM32; ++d) {
    reorder.push_back(d);
  }

  for (auto s : state) {
    state.PauseTiming();
    for (int64_t i = 0; i < N; ++i) {
      for (int d = 0; d < NDIM32; ++d) {
        ix_t(i, d) = rnd.Rand64() % 1000;
      }
    }
    SparseTensor st;
    TF_ASSERT_OK(SparseTensor::Create(ix, vals, shape, order, &st));

    state.ResumeTiming();
    st.Reorder<tstring>(reorder);
  }
}

BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(10, 2);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(100, 2);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(1000, 2);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(10000, 2);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(100000, 2);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(10, 3);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(100, 3);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(1000, 3);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(10000, 3);
BENCHMARK(BM_SparseReorderFloat)->UseRealTime()->ArgPair(100000, 3);

BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(10, 2);
BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(100, 2);
BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(1000, 2);
BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(10000, 2);
BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(10, 3);
BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(100, 3);
BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(1000, 3);
BENCHMARK(BM_SparseReorderString)->UseRealTime()->ArgPair(10000, 3);

}  // namespace
}  // namespace sparse
}  // namespace tensorflow
