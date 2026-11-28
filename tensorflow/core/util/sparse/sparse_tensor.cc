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

#include <cstdint>
#include <limits>

#include "tensorflow/core/lib/strings/strcat.h"

namespace tensorflow {
namespace sparse {

namespace {

int UnsafeGetDimsFromIx(const Tensor& ix) {
  DCHECK(TensorShapeUtils::IsMatrix(ix.shape()));
  DCHECK_LE(ix.dim_size(1), std::numeric_limits<int>::max());
  return static_cast<int>(ix.dim_size(1));
}

absl::Status GetDimsFromIx(const Tensor& ix, int* result) {
  if (!TensorShapeUtils::IsMatrix(ix.shape())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "indices must be a matrix, but got: ", ix.shape().DebugString()));
  }
  if (ix.dim_size(1) > std::numeric_limits<int>::max()) {
    return absl::InvalidArgumentError(
        absl::StrCat("indices rank exceeds int max, got: ", ix.dim_size(1)));
  }
  *result = UnsafeGetDimsFromIx(ix);
  return absl::Status();
}

}  // namespace

/* static */ absl::Status SparseTensor::Create(Tensor ix, Tensor vals,
                                               const VarDimArray shape,
                                               const VarDimArray order,
                                               SparseTensor* result) {
  if (ix.dtype() != DT_INT64) {
    return absl::InvalidArgumentError(
        absl::StrCat("indices must be type int64 but got: ", ix.dtype()));
  }
  if (!TensorShapeUtils::IsVector(vals.shape())) {
    return absl::InvalidArgumentError(absl::StrCat(
        "vals must be a vec, but got: ", vals.shape().DebugString()));
  }
  int dims = 0;
  TF_RETURN_IF_ERROR(GetDimsFromIx(ix, &dims));
  if (ix.shape().dim_size(0) != vals.shape().dim_size(0)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "indices and values rows (indexing "
        "dimension) must match. (indices = ",
        ix.shape().dim_size(0), ", values = ", vals.shape().dim_size(0), ")"));
  }
  if (order.size() != static_cast<size_t>(dims)) {
    return absl::InvalidArgumentError(
        "Order length must be SparseTensor rank.");
  }
  if (shape.size() != static_cast<size_t>(dims)) {
    return absl::InvalidArgumentError("Shape rank must be SparseTensor rank.");
  }

  result->ix_ = std::move(ix);
  result->vals_ = std::move(vals);
  result->shape_.assign(shape.begin(), shape.end());
  result->order_.assign(order.begin(), order.end());
  result->dims_ = dims;
  return absl::OkStatus();
}

/* static */ absl::Status SparseTensor::Create(Tensor ix, Tensor vals,
                                               const TensorShape& shape,
                                               SparseTensor* result) {
  return Create(std::move(ix), std::move(vals), TensorShapeToVector(shape),
                UndefinedOrder(TensorShapeToVector(shape)), result);
}

/* static */ absl::Status SparseTensor::Create(Tensor ix, Tensor vals,
                                               const VarDimArray shape,
                                               SparseTensor* result) {
  return Create(std::move(ix), std::move(vals), shape, UndefinedOrder(shape),
                result);
}

/* static */ absl::Status SparseTensor::Create(Tensor ix, Tensor vals,
                                               const TensorShape& shape,
                                               const VarDimArray order,
                                               SparseTensor* result) {
  return Create(std::move(ix), std::move(vals), TensorShapeToVector(shape),
                order, result);
}

SparseTensor::SparseTensor(Tensor ix, Tensor vals, const VarDimArray shape,
                           const VarDimArray order)
    : ix_(std::move(ix)),
      vals_(std::move(vals)),
      shape_(shape.begin(), shape.end()),
      order_(order.begin(), order.end()),
      dims_(UnsafeGetDimsFromIx(ix_)) {
  DCHECK_EQ(ix_.dtype(), DT_INT64)
      << "indices must be type int64 but got: " << ix_.dtype();
  DCHECK(TensorShapeUtils::IsVector(vals_.shape()))
      << "vals must be a vec, but got: " << vals_.shape().DebugString();
  DCHECK_EQ(ix_.shape().dim_size(0), vals_.shape().dim_size(0))
      << "indices and values rows (indexing dimension) must match.";
  DCHECK_EQ(order.size(), dims_) << "Order length must be SparseTensor rank.";
  DCHECK_EQ(shape.size(), dims_) << "Shape rank must be SparseTensor rank.";
}

// Optimized version of `IndicesValid()` with the following requirements:
// * The sparse tensor is one-dimensional.
//
// Returns true if the indices are valid, otherwise false.
// NOTE(mrry): If this method returns false, call IndicesValidHelper<true>()
// to obtain a meaningful error message.
bool SparseTensor::IndicesValidVectorFastPath() const {
  DCHECK_EQ(shape_.size(), 1);
  DCHECK_EQ(order_[0], 0);
  DCHECK_GE(shape_[0], 0);

  const int64_t max_index = shape_[0];

  // We maintain separate bools for each validation predicate to enable
  // vectorization across loop iterations.
  bool index_in_range_valid = true;
  bool order_valid = true;

  int64_t prev_index = -1;
  const auto ix_t = ix_.matrix<int64_t>();
  const int64_t* const index_base_ptr = ix_t.data();

  for (std::size_t n = 0; n < ix_t.dimension(0); ++n) {
    const int64_t index = index_base_ptr[n];
    index_in_range_valid = index_in_range_valid & (index < max_index);
    order_valid = order_valid & (index > prev_index);
    prev_index = index;
  }

  return index_in_range_valid & order_valid;
}

// Optimized version of `IndicesValid()` with the following requirements:
// * The sparse tensor is two-dimensional.
// * The tensor's indices are in the "standard" (lexicographic) order.
// * All of the tensor's indices fit within the range of a signed int32.
//
// Returns true if the indices are valid, otherwise false.
// NOTE(mrry): If this method returns false, call IndicesValidHelper<true>()
// to obtain a meaningful error message.
bool SparseTensor::IndicesValidMatrix32BitFastPath() const {
  const auto ix_t = ix_.matrix<int64_t>();
  const int64_t* const shape_ptr = shape_.data();

  DCHECK_EQ(shape_.size(), 2);
  DCHECK_EQ(order_[0], 0);
  DCHECK_EQ(order_[1], 1);
  DCHECK_GE(shape_ptr[0], 0);
  DCHECK_LE(shape_ptr[0], std::numeric_limits<int32_t>::max());
  DCHECK_GE(shape_ptr[1], 0);
  DCHECK_LE(shape_ptr[1], std::numeric_limits<int32_t>::max());

  const int64_t max_rows = shape_ptr[0];
  const int64_t max_cols = shape_ptr[1];

  // We maintain separate bools for each validation predicate to enable
  // vectorization across loop iterations.
  bool row_in_range_valid = true;
  bool col_in_range_valid = true;
  bool order_valid = true;

  int64_t prev_index = -1;

  // Each row of the indices matrix stores two int64_t elements: (row, col).
  const int64_t* const index_base_ptr = ix_t.data();
  constexpr size_t kInt64ElementsPerRow = 2;

  for (std::size_t n = 0; n < ix_t.dimension(0); ++n) {
    const int64_t row = index_base_ptr[n * kInt64ElementsPerRow];
    const int64_t col = index_base_ptr[n * kInt64ElementsPerRow + 1];

    // Validate that row and column indices are within [0, max_rows) and
    // [0, max_cols). Since max_rows, max_cols <= INT32_MAX, valid values fit
    // in non-negative 31-bit integers with zero high 32 bits.
    row_in_range_valid = row_in_range_valid & (row >= 0) & (row < max_rows);
    col_in_range_valid = col_in_range_valid & (col >= 0) & (col < max_cols);

    // Interpret valid (row, col) pairs as a concatenated non-negative 64-bit
    // integer, and validate that the concatenated indices are in strictly
    // increasing order. Masking to 31 bits keeps the packed value within
    // [0, INT64_MAX] without signed overflow or sign-changing conversions on
    // invalid inputs, while preserving the exact key for all valid indices.
    const int64_t concatenated_index = static_cast<int64_t>(
        ((static_cast<uint64_t>(row) & 0x7fffffffULL) << 32) |
        (static_cast<uint64_t>(col) & 0x7fffffffULL));
    order_valid = order_valid & (concatenated_index > prev_index);
    prev_index = concatenated_index;
  }

  return row_in_range_valid & col_in_range_valid & order_valid;
}

template <bool standard_order>
absl::Status SparseTensor::IndicesValidHelper() const {
  const auto ix_t = ix_.matrix<int64_t>();
  const int64_t* const shape_ptr = shape_.data();

  for (std::size_t n = 0; n < num_entries(); ++n) {
    bool valid = true;
    bool different = false;
    bool increasing = true;
    if (n == 0) {
      for (int di = 0; di < dims_; ++di) {
        if (ix_t(n, di) < 0 || ix_t(n, di) >= shape_ptr[di]) valid = false;
      }
      different = true;
    } else {
      for (int di = 0; di < dims_; ++di) {
        if (ix_t(n, di) < 0 || ix_t(n, di) >= shape_ptr[di]) valid = false;
        int ordered_dim;
        if (standard_order) {
          ordered_dim = di;
        } else {
          ordered_dim = static_cast<int>(order_[di]);
        }
        const int64_t curr = ix_t(n, ordered_dim);
        const int64_t prev = ix_t(n - 1, ordered_dim);
        if (curr > prev) different = true;
        if (!different && curr < prev) increasing = false;
      }
    }
    if (TF_PREDICT_FALSE(!valid || !increasing || !different)) {
      std::string index = absl::StrCat("indices[", n, "] = [");
      for (int di = 0; di < dims_; ++di) {
        absl::StrAppend(&index, ix_t(n, di), di < dims_ - 1 ? "," : "]");
      }
      if (!valid) {
        return absl::InvalidArgumentError(
            absl::StrCat(index, " is out of bounds: need 0 <= index < [",
                         absl::StrJoin(shape_, ","), "]"));
      }
      if (!increasing) {
        return absl::InvalidArgumentError(absl::StrCat(
            index,
            " is out of order. Many sparse ops require sorted indices.\n"
            "    Use `tf.sparse.reorder` to create a correctly ordered copy."
            "\n\n"));
      }
      if (!different) {
        return absl::InvalidArgumentError(absl::StrCat(index, " is repeated"));
      }
    }
  }

  return absl::OkStatus();
}

absl::Status SparseTensor::IndicesValid() const {
  if (ix_.dtype() != DT_INT64 || !TensorShapeUtils::IsMatrix(ix_.shape()) ||
      !ix_.IsInitialized() || !ix_.IsAligned() || dims_ < 0 ||
      ix_.dim_size(1) != dims_ || shape_.size() != static_cast<size_t>(dims_) ||
      order_.size() != static_cast<size_t>(dims_)) {
    return absl::InvalidArgumentError(
        "SparseTensor indices, shape, and order metadata are invalid.");
  }

  bool standard_order = true;
  for (size_t i = 0; i < order_.size(); ++i) {
    if (order_[i] < 0) {
      return absl::FailedPreconditionError(
          "Order was not provided.  Provide an order at "
          "construction time or run ReorderInPlace");
    }
    standard_order = standard_order && order_[i] == static_cast<int64_t>(i);
  }
  if (!standard_order) {
    absl::InlinedVector<bool, 8> seen_dim(dims_, false);
    for (size_t i = 0; i < order_.size(); ++i) {
      if (order_[i] >= dims_ || seen_dim[order_[i]]) {
        return absl::InvalidArgumentError(
            absl::StrCat("Order must be a permutation of [0, ", dims_,
                         "), got: [", absl::StrJoin(order_, ","), "]"));
      }
      seen_dim[order_[i]] = true;
    }
  }

  for (size_t i = 0; i < shape_.size(); ++i) {
    if (shape_[i] < 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "SparseTensor shape dimensions must be non-negative, got: [",
          absl::StrJoin(shape_, ","), "]"));
    }
  }

  if (standard_order) {
    if (shape_.size() == 1) {
      if (IndicesValidVectorFastPath()) {
        return absl::OkStatus();
      }
    } else if (shape_.size() == 2 &&
               shape_[0] <= std::numeric_limits<int32_t>::max() &&
               shape_[1] <= std::numeric_limits<int32_t>::max()) {
      if (IndicesValidMatrix32BitFastPath()) {
        return absl::OkStatus();
      }
    }
    return IndicesValidHelper<true>();
  } else {
    return IndicesValidHelper<false>();
  }
}

}  // namespace sparse
}  // namespace tensorflow
