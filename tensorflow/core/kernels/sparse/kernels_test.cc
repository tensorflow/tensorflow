/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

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

#include "tensorflow/core/kernels/sparse/kernels.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/framework/variant_tensor_data.h"
#include "tensorflow/core/kernels/sparse/sparse_matrix.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"
#include "tsl/platform/errors.h"
#include "tsl/platform/status_matchers.h"

namespace tensorflow {
namespace {

TEST(SparseTensorToCSRSparseMatrix, SingleBatchConversion) {
  // Single matrix of size 4 x 5.
  const auto indices =
      test::AsTensor<int64_t>({0, 0, 2, 3, 2, 4, 3, 0}, TensorShape({4, 2}));
  Tensor batch_ptr(DT_INT32, {2});
  Tensor csr_col_ind(DT_INT32, {4});
  auto csr_row_ptr = test::AsTensor<int32_t>({0, 0, 0, 0, 0});

  functor::SparseTensorToCSRSparseMatrixCPUFunctor coo_to_csr;
  TF_EXPECT_OK(coo_to_csr(/*batch_size=*/1, /*num_rows=*/4, /*num_cols=*/5,
                          indices.template matrix<int64_t>(),
                          batch_ptr.vec<int32_t>(), csr_row_ptr.vec<int32_t>(),
                          csr_col_ind.vec<int32_t>()));

  test::ExpectTensorEqual<int32_t>(batch_ptr, test::AsTensor<int32_t>({0, 4}));
  test::ExpectTensorEqual<int32_t>(csr_row_ptr,
                                   test::AsTensor<int32_t>({0, 1, 1, 3, 4}));
  test::ExpectTensorEqual<int32_t>(csr_col_ind,
                                   test::AsTensor<int32_t>({0, 3, 4, 0}));
}

TEST(SparseTensorToCSRSparseMatrix, BatchConversion) {
  // Batch of 3 matrices, each having dimension [3, 4] with 3 non-zero elements.
  const auto indices = test::AsTensor<int64_t>({0, 0, 0,  //
                                                0, 2, 3,  //
                                                2, 0, 1},
                                               TensorShape({3, 3}));
  Tensor batch_ptr(DT_INT32, {4});
  Tensor csr_col_ind(DT_INT32, {3});
  // row pointers have size = batch_size * (num_rows + 1) = 3 * 4 = 12
  Tensor csr_row_ptr(DT_INT32, {12});
  test::FillFn<int32_t>(&csr_row_ptr, [](int unused) { return 0; });

  functor::SparseTensorToCSRSparseMatrixCPUFunctor coo_to_csr;
  TF_EXPECT_OK(coo_to_csr(/*batch_size=*/3, /*num_rows=*/3, /*num_cols=*/4,
                          indices.template matrix<int64_t>(),
                          batch_ptr.vec<int32_t>(), csr_row_ptr.vec<int32_t>(),
                          csr_col_ind.vec<int32_t>()));

  test::ExpectTensorEqual<int32_t>(batch_ptr,
                                   test::AsTensor<int32_t>({0, 2, 2, 3}));
  test::ExpectTensorEqual<int32_t>(csr_row_ptr,
                                   test::AsTensor<int32_t>({0, 1, 1, 2,  //
                                                            0, 0, 0, 0,  //
                                                            0, 1, 1, 1}));
  test::ExpectTensorEqual<int32_t>(csr_col_ind,
                                   test::AsTensor<int32_t>({0, 3, 1}));
}

TEST(SparseTensorToCSRSparseMatrix, InvalidBatchThrowsIllegalArgument) {
  const auto indices =
      test::AsTensor<int64_t>({0, 0, 0,  //
                               4, 2, 3,  // Batch out of bounds.
                               2, 0, 1},
                              TensorShape({3, 3}));
  Tensor batch_ptr(DT_INT32, {4});
  Tensor csr_col_ind(DT_INT32, {3});
  // row pointers have size = batch_size * (num_rows + 1) = 3 * 4 = 12
  Tensor csr_row_ptr(DT_INT32, {12});
  test::FillFn<int32_t>(&csr_row_ptr, [](int unused) { return 0; });

  functor::SparseTensorToCSRSparseMatrixCPUFunctor coo_to_csr;
  EXPECT_THAT(
      coo_to_csr(/*batch_size=*/3, /*num_rows=*/3, /*num_cols=*/4,
                 indices.template matrix<int64_t>(), batch_ptr.vec<int32_t>(),
                 csr_row_ptr.vec<int32_t>(), csr_col_ind.vec<int32_t>()),
      absl_testing::StatusIs(tsl::error::Code::INVALID_ARGUMENT,
                             ::testing::ContainsRegex(
                                 "Batch index .* is outside of valid range")));
}

TEST(SparseTensorToCSRSparseMatrix, OutOfOrderBatchThrowsIllegalArgument) {
  const auto indices =
      test::AsTensor<int64_t>({2, 0, 0,  //
                               0, 0, 0},
                              TensorShape({2, 3}));
  Tensor batch_ptr(DT_INT32, {4});
  Tensor csr_col_ind(DT_INT32, {2});
  Tensor csr_row_ptr(DT_INT32, {12});
  test::FillFn<int32_t>(&csr_row_ptr, [](int unused) { return 0; });

  functor::SparseTensorToCSRSparseMatrixCPUFunctor coo_to_csr;
  EXPECT_THAT(
      coo_to_csr(/*batch_size=*/3, /*num_rows=*/3, /*num_cols=*/4,
                 indices.template matrix<int64_t>(), batch_ptr.vec<int32_t>(),
                 csr_row_ptr.vec<int32_t>(), csr_col_ind.vec<int32_t>()),
      absl_testing::StatusIs(
          tsl::error::Code::INVALID_ARGUMENT,
          ::testing::HasSubstr(
              "Batch index 0 is out of order; batch indices must be "
              "non-decreasing")));
}

TEST(SparseTensorToCSRSparseMatrix, InvalidRowThrowsIllegalArgument) {
  const auto indices = test::AsTensor<int64_t>({0, 0, 0,   //
                                                1, 4, 3,   // Row out of bounds.
                                                2, 0, 1},  //
                                               TensorShape({3, 3}));
  Tensor batch_ptr(DT_INT32, {4});
  Tensor csr_col_ind(DT_INT32, {3});
  // row pointers have size = batch_size * (num_rows + 1) = 3 * 4 = 12
  Tensor csr_row_ptr(DT_INT32, {12});
  test::FillFn<int32_t>(&csr_row_ptr, [](int unused) { return 0; });

  functor::SparseTensorToCSRSparseMatrixCPUFunctor coo_to_csr;
  EXPECT_THAT(
      coo_to_csr(/*batch_size=*/3, /*num_rows=*/3, /*num_cols=*/4,
                 indices.template matrix<int64_t>(), batch_ptr.vec<int32_t>(),
                 csr_row_ptr.vec<int32_t>(), csr_col_ind.vec<int32_t>()),
      absl_testing::StatusIs(
          tsl::error::Code::INVALID_ARGUMENT,
          ::testing::ContainsRegex("Row index .* is outside of valid range")));
}

TEST(SparseTensorToCSRSparseMatrix, InvalidColThrowsIllegalArgument) {
  const auto indices = test::AsTensor<int64_t>({0, 0, 0,   //
                                                1, 2, 6,   // Col out of bounds.
                                                2, 0, 1},  //
                                               TensorShape({3, 3}));
  Tensor batch_ptr(DT_INT32, {4});
  Tensor csr_col_ind(DT_INT32, {3});
  // row pointers have size = batch_size * (num_rows + 1) = 3 * 4 = 12
  Tensor csr_row_ptr(DT_INT32, {12});
  test::FillFn<int32_t>(&csr_row_ptr, [](int unused) { return 0; });

  functor::SparseTensorToCSRSparseMatrixCPUFunctor coo_to_csr;
  EXPECT_THAT(
      coo_to_csr(/*batch_size=*/3, /*num_rows=*/3, /*num_cols=*/4,
                 indices.template matrix<int64_t>(), batch_ptr.vec<int32_t>(),
                 csr_row_ptr.vec<int32_t>(), csr_col_ind.vec<int32_t>()),
      absl_testing::StatusIs(tsl::error::Code::INVALID_ARGUMENT,
                             ::testing::ContainsRegex(
                                 "Column index .* is outside of valid range")));
}

TEST(SparseTensorToCSRSparseMatrix, InvalidRankIllegalArgument) {
  const auto indices =
      test::AsTensor<int64_t>({0, 0, 0, 0,           //
                               1, 2, 2, 3,           //
                               2, 0, 1, 2},          //
                              TensorShape({3, 4}));  // Too many columns.
  Tensor batch_ptr(DT_INT32, {4});
  Tensor csr_col_ind(DT_INT32, {3});
  // row pointers have size = batch_size * (num_rows + 1) = 3 * 4 = 12
  Tensor csr_row_ptr(DT_INT32, {12});
  test::FillFn<int32_t>(&csr_row_ptr, [](int unused) { return 0; });

  functor::SparseTensorToCSRSparseMatrixCPUFunctor coo_to_csr;
  EXPECT_THAT(
      coo_to_csr(/*batch_size=*/3, /*num_rows=*/3, /*num_cols=*/4,
                 indices.template matrix<int64_t>(), batch_ptr.vec<int32_t>(),
                 csr_row_ptr.vec<int32_t>(), csr_col_ind.vec<int32_t>()),
      absl_testing::StatusIs(tsl::error::Code::INVALID_ARGUMENT,
                             ::testing::ContainsRegex(
                                 "Indices must have either 2 or 3 columns.")));
}

TEST(CSRSparseMatrix, DecodeRejectsOutOfBoundsColIndices) {
  // A valid 1 x 3 CSR matrix with a single non-zero at column 1.
  const auto dense_shape = test::AsTensor<int64_t>({1, 3}, TensorShape({2}));
  const auto batch_pointers = test::AsTensor<int32_t>({0, 1}, TensorShape({2}));
  const auto row_pointers = test::AsTensor<int32_t>({0, 1}, TensorShape({2}));
  const auto col_indices = test::AsTensor<int32_t>({1}, TensorShape({1}));
  const auto values = test::AsTensor<float>({1.0f}, TensorShape({1}));

  CSRSparseMatrix matrix;
  TF_ASSERT_OK(CSRSparseMatrix::CreateCSRSparseMatrix(
      DT_FLOAT, dense_shape, batch_pointers, row_pointers, col_indices, values,
      &matrix));

  VariantTensorData data;
  matrix.Encode(&data);

  // The untouched encoding round-trips.
  CSRSparseMatrix roundtrip;
  EXPECT_TRUE(roundtrip.Decode(data));

  // Column index 3 is outside the valid range [0, num_cols = 3); the shapes are
  // unchanged so ValidateTypesAndShapes still passes, but Decode must reject
  // it.
  data.tensors_[3] = test::AsTensor<int32_t>({3}, TensorShape({1}));
  CSRSparseMatrix tampered;
  EXPECT_FALSE(tampered.Decode(data));
}

TEST(CSRSparseMatrix, DecodeValidationOutOfBoundsColIndices) {
  // A valid 4 x 5 CSR matrix with four non-zeros spread across the rows.
  const auto dense_shape = test::AsTensor<int64_t>({4, 5}, TensorShape({2}));
  const auto batch_pointers = test::AsTensor<int32_t>({0, 4}, TensorShape({2}));
  const auto row_pointers =
      test::AsTensor<int32_t>({0, 1, 1, 3, 4}, TensorShape({5}));
  const auto col_indices =
      test::AsTensor<int32_t>({0, 3, 4, 0}, TensorShape({4}));
  const auto values =
      test::AsTensor<float>({1.0f, 2.0f, 3.0f, 4.0f}, TensorShape({4}));

  CSRSparseMatrix matrix;
  TF_ASSERT_OK(CSRSparseMatrix::CreateCSRSparseMatrix(
      DT_FLOAT, dense_shape, batch_pointers, row_pointers, col_indices, values,
      &matrix));

  VariantTensorData data;
  matrix.Encode(&data);

  // Push a single column index out of range (num_cols = 5) while leaving the
  // shapes untouched, so only the value check can catch it.
  data.tensors_[3].flat<int32_t>()(0) = 100;
  CSRSparseMatrix tampered;
  EXPECT_FALSE(tampered.Decode(data));
}

// Encodes a valid batched (rank-3) 2 x 2 x 3 CSR matrix with 3 non-zeros:
// batch 0 has one non-zero in each row, batch 1 has one non-zero in row 0.
VariantTensorData EncodeValidBatchedMatrix() {
  const auto dense_shape = test::AsTensor<int64_t>({2, 2, 3}, TensorShape({3}));
  const auto batch_pointers =
      test::AsTensor<int32_t>({0, 2, 3}, TensorShape({3}));
  const auto row_pointers =
      test::AsTensor<int32_t>({0, 1, 2, 0, 1, 1}, TensorShape({6}));
  const auto col_indices = test::AsTensor<int32_t>({0, 2, 1}, TensorShape({3}));
  const auto values =
      test::AsTensor<float>({1.0f, 2.0f, 3.0f}, TensorShape({3}));
  CSRSparseMatrix matrix;
  TF_CHECK_OK(CSRSparseMatrix::CreateCSRSparseMatrix(
      DT_FLOAT, dense_shape, batch_pointers, row_pointers, col_indices, values,
      &matrix));
  VariantTensorData data;
  matrix.Encode(&data);
  return data;
}

TEST(CSRSparseMatrix, DecodeAcceptsValidBatchedMatrix) {
  CSRSparseMatrix decoded;
  EXPECT_TRUE(decoded.Decode(EncodeValidBatchedMatrix()));
}

TEST(CSRSparseMatrix, DecodeAcceptsEmptyMatrix) {
  const auto dense_shape = test::AsTensor<int64_t>({2, 3}, TensorShape({2}));
  const auto batch_pointers = test::AsTensor<int32_t>({0, 0}, TensorShape({2}));
  const auto row_pointers =
      test::AsTensor<int32_t>({0, 0, 0}, TensorShape({3}));
  const Tensor col_indices(DT_INT32, TensorShape({0}));
  const Tensor values(DT_FLOAT, TensorShape({0}));
  CSRSparseMatrix matrix;
  TF_ASSERT_OK(CSRSparseMatrix::CreateCSRSparseMatrix(
      DT_FLOAT, dense_shape, batch_pointers, row_pointers, col_indices, values,
      &matrix));
  VariantTensorData data;
  matrix.Encode(&data);
  CSRSparseMatrix decoded;
  EXPECT_TRUE(decoded.Decode(data));
}

TEST(CSRSparseMatrix, DecodeRejectsInvalidComponentValues) {
  struct Case {
    const char* name;
    int tensor_index;  // 1: batch_pointers, 2: row_pointers, 3: col_indices.
    std::vector<int32_t> contents;
  };
  const std::vector<Case> cases = {
      {"negative column index", 3, {0, -1, 1}},
      {"batch_pointers[0] != 0", 1, {1, 2, 3}},
      {"non-monotonic batch_pointers", 1, {0, 4, 3}},
      {"batch_pointers[batch_size] != nnz", 1, {0, 2, 2}},
      {"row_pointers do not start at 0", 2, {1, 1, 2, 0, 1, 1}},
      {"decreasing row_pointers", 2, {0, 2, 1, 0, 1, 1}},
      {"last row_pointer != batch nnz", 2, {0, 1, 1, 0, 1, 1}},
  };
  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    VariantTensorData data = EncodeValidBatchedMatrix();
    Tensor tampered_tensor(
        DT_INT32, TensorShape({static_cast<int64_t>(c.contents.size())}));
    std::copy(c.contents.begin(), c.contents.end(),
              tampered_tensor.flat<int32_t>().data());
    ASSERT_EQ(tampered_tensor.shape(), data.tensors_[c.tensor_index].shape());
    data.tensors_[c.tensor_index] = tampered_tensor;
    CSRSparseMatrix tampered;
    EXPECT_FALSE(tampered.Decode(data));
  }
}

TEST(CSRSparseMatrix, DecodeRejectsUninitializedBatchPointers) {
  VariantTensorData data = EncodeValidBatchedMatrix();
  // A default-constructed tensor is uninitialized and backed by a null buffer;
  // Decode must reject it instead of dereferencing flat<int32_t>().data() on
  // the host.
  data.tensors_[1] = Tensor();
  CSRSparseMatrix decoded;
  EXPECT_FALSE(decoded.Decode(data));
}

TEST(CSRSparseMatrix, DecodeRejectsNegativeDenseShapeDimension) {
  for (const auto& shape_vals :
       std::vector<std::vector<int64_t>>{{-1, 2, 3}, {2, -1, 3}, {2, 2, -1}}) {
    VariantTensorData data = EncodeValidBatchedMatrix();
    data.tensors_[0] = test::AsTensor<int64_t>(shape_vals, TensorShape({3}));
    CSRSparseMatrix tampered;
    EXPECT_FALSE(tampered.Decode(data));

    CSRSparseMatrix created;
    EXPECT_THAT(
        CSRSparseMatrix::CreateCSRSparseMatrix(
            DT_FLOAT, data.tensors_[0], data.tensors_[1], data.tensors_[2],
            data.tensors_[3], data.tensors_[4], &created),
        absl_testing::StatusIs(
            tsl::error::Code::INVALID_ARGUMENT,
            ::testing::HasSubstr("dense_shape has a negative dimension")));
  }
  for (const auto& shape_vals :
       std::vector<std::vector<int64_t>>{{-1, 3}, {2, -1}}) {
    const auto dense_shape =
        test::AsTensor<int64_t>(shape_vals, TensorShape({2}));
    const auto batch_pointers =
        test::AsTensor<int32_t>({0, 0}, TensorShape({2}));
    const auto row_pointers =
        test::AsTensor<int32_t>({0, 0, 0}, TensorShape({3}));
    const Tensor col_indices(DT_INT32, TensorShape({0}));
    const Tensor values(DT_FLOAT, TensorShape({0}));
    CSRSparseMatrix created;
    EXPECT_THAT(
        CSRSparseMatrix::CreateCSRSparseMatrix(DT_FLOAT, dense_shape,
                                               batch_pointers, row_pointers,
                                               col_indices, values, &created),
        absl_testing::StatusIs(
            tsl::error::Code::INVALID_ARGUMENT,
            ::testing::HasSubstr("dense_shape has a negative dimension")));
  }
}

TEST(CSRSparseMatrix, DecodeRejectsOverflowingDenseShape) {
  // ValidateTypesAndShapes must reject dense_shape dimensions where
  // num_rows + 1 or batch_size * (num_rows + 1) would overflow signed int64_t.
  // ValidateDenseShape bounds each dimension before evaluating the product.
  for (const auto& shape_vals : std::vector<std::vector<int64_t>>{
           {2, std::numeric_limits<int64_t>::max(), 1},
           {2, std::numeric_limits<int64_t>::max() / 2, 1}}) {
    VariantTensorData data = EncodeValidBatchedMatrix();
    data.tensors_[0] = test::AsTensor<int64_t>(shape_vals, TensorShape({3}));
    data.tensors_[2] = Tensor(DT_INT32, TensorShape({0}));
    CSRSparseMatrix tampered;
    EXPECT_FALSE(tampered.Decode(data));

    CSRSparseMatrix created;
    EXPECT_THAT(
        CSRSparseMatrix::CreateCSRSparseMatrix(
            DT_FLOAT, data.tensors_[0], data.tensors_[1], data.tensors_[2],
            data.tensors_[3], data.tensors_[4], &created),
        absl_testing::StatusIs(
            tsl::error::Code::INVALID_ARGUMENT,
            ::testing::HasSubstr("dense_shape dimensions must be < Int32Max")));
  }
  {
    const auto dense_shape = test::AsTensor<int64_t>(
        {std::numeric_limits<int64_t>::max(), 1}, TensorShape({2}));
    const auto batch_pointers =
        test::AsTensor<int32_t>({0, 0}, TensorShape({2}));
    const Tensor row_pointers(DT_INT32, TensorShape({0}));
    const Tensor col_indices(DT_INT32, TensorShape({0}));
    const Tensor values(DT_FLOAT, TensorShape({0}));
    CSRSparseMatrix created;
    EXPECT_THAT(
        CSRSparseMatrix::CreateCSRSparseMatrix(DT_FLOAT, dense_shape,
                                               batch_pointers, row_pointers,
                                               col_indices, values, &created),
        absl_testing::StatusIs(
            tsl::error::Code::INVALID_ARGUMENT,
            ::testing::HasSubstr("dense_shape dimensions must be < Int32Max")));
  }
}

TEST(CSRSparseMatrix, ValidateDenseShape) {
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  for (const auto& shape_vals : std::vector<std::vector<int64_t>>{
           {3, 4}, {2, 3, 4}, {0, kInt32Max - 1, 1}, {1, kInt32Max - 1}}) {
    TF_EXPECT_OK(CSRSparseMatrix::ValidateDenseShape(test::AsTensor<int64_t>(
        shape_vals, TensorShape({static_cast<int64_t>(shape_vals.size())}))));
  }

  struct InvalidCase {
    std::vector<int64_t> shape_vals;
    std::string error;
  };
  for (const auto& [shape_vals, error] : std::vector<InvalidCase>{
           {{2, 3, 4, 5}, "dense_shape should be a 2- or 3- vector"},
           {{-1, 2, 3}, "dense_shape has a negative dimension"},
           {{2, -1}, "dense_shape has a negative dimension"},
           // (num_rows + 1) * batch_size would wrap around int64 to 8.
           {{4, 0x4000000000000001, 10}, "dimensions must be < Int32Max"},
           {{0, kInt32Max, 1}, "dimensions must be < Int32Max"},
           {{2, kInt32Max}, "dimensions must be < Int32Max"},
           {{kInt32Max, 1, 1}, "dimensions must be < Int32Max"},
           {{2, kInt32Max / 2, 1}, "row_pointers size"}}) {
    EXPECT_THAT(CSRSparseMatrix::ValidateDenseShape(test::AsTensor<int64_t>(
                    shape_vals,
                    TensorShape({static_cast<int64_t>(shape_vals.size())}))),
                absl_testing::StatusIs(tsl::error::Code::INVALID_ARGUMENT,
                                       ::testing::HasSubstr(error)));
  }
  EXPECT_THAT(CSRSparseMatrix::ValidateDenseShape(
                  test::AsTensor<int32_t>({2, 3}, TensorShape({2}))),
              absl_testing::StatusIs(tsl::error::Code::INVALID_ARGUMENT,
                                     ::testing::HasSubstr("!= int64")));
}

}  // namespace
}  // namespace tensorflow

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
