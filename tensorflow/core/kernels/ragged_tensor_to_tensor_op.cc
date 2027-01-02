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

#define EIGEN_USE_THREADS

#include <stddef.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "tensorflow/core/framework/kernel_def_builder.h"
#include "tensorflow/core/framework/numeric_types.h"
#include "tensorflow/core/framework/op.h"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/framework/op_requires.h"
#include "tensorflow/core/framework/register_types.h"
#include "tensorflow/core/framework/shape_inference.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_shape.pb.h"
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/kernels/broadcast_to_op.h"
#include "tensorflow/core/kernels/list_kernels.h"
#include "tensorflow/core/lib/core/errors.h"
#include "tensorflow/core/lib/core/status.h"
#include "tensorflow/core/platform/bfloat16.h"
#include "tensorflow/core/platform/types.h"
#include "tensorflow/core/util/bcast.h"
#include "tensorflow/core/util/ragged_to_dense_util.h"

namespace tensorflow {

namespace {
typedef Eigen::ThreadPoolDevice CPUDevice;
using ::std::vector;

const int kShapeInputIndex = 0;
const int kValueInputIndex = 1;
const int kDefaultValueInputIndex = 2;
const int kFirstPartitionInputIndex = 3;

template <typename INDEX_TYPE>
class RaggedTensorToTensorBaseOp : public OpKernel {
 public:
  typedef
      typename ::tensorflow::TTypes<const INDEX_TYPE>::Flat RowPartitionTensor;

  explicit RaggedTensorToTensorBaseOp(OpKernelConstruction* context)
      : OpKernel(context) {
    OP_REQUIRES_OK(context, GetRowPartitionTypes<OpKernelConstruction>(
                                context, &row_partition_types_));
    ragged_rank_ = GetRaggedRank(row_partition_types_);
  }

  // Returns the relationship between dimension and dimension + 1.
  RowPartitionType GetRowPartitionTypeByDimension(int dimension) {
    if (row_partition_types_[0] == RowPartitionType::FIRST_DIM_SIZE) {
      return row_partition_types_[dimension + 1];
    } else {
      return row_partition_types_[dimension];
    }
  }

  // Returns the relationship between dimension and dimension + 1.
  RowPartitionTensor GetRowPartitionTensor(OpKernelContext* c, int dimension) {
    if (row_partition_types_[0] == RowPartitionType::FIRST_DIM_SIZE) {
      return c->input(dimension + 1 + kFirstPartitionInputIndex)
          .flat<INDEX_TYPE>();
    } else {
      return c->input(dimension + kFirstPartitionInputIndex).flat<INDEX_TYPE>();
    }
  }

  absl::Status GetMaxWidth(OpKernelContext* c, int dimension,
                           INDEX_TYPE* result) {
    const RowPartitionTensor row_partition_tensor =
        GetRowPartitionTensor(c, dimension - 1);
    switch (GetRowPartitionTypeByDimension(dimension - 1)) {
      case RowPartitionType::VALUE_ROWIDS:
        *result = GetMaxWidthValueRowID(row_partition_tensor);
        return absl::OkStatus();
      case RowPartitionType::ROW_SPLITS:
        *result = GetMaxWidthRowSplit(row_partition_tensor);
        return absl::OkStatus();
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Cannot handle partition type ",
                         RowPartitionTypeToString(
                             GetRowPartitionTypeByDimension(dimension - 1))));
    }
  }

  static absl::Status ValidateRowSplits(const RowPartitionTensor& row_split) {
    if (row_split.size() == 0) {
      return absl::InvalidArgumentError("Row split tensor must not be empty.");
    }
    if (row_split(0) != 0) {
      return absl::InvalidArgumentError(absl::StrCat(
          "First value of row_split must be 0, got ", row_split(0)));
    }
    for (Eigen::Index i = 1; i < row_split.size(); ++i) {
      if (row_split(i) < row_split(i - 1)) {
        return absl::InvalidArgumentError(
            absl::StrCat("row_split must be monotonically increasing, got ",
                         row_split(i), " after ", row_split(i - 1)));
      }
    }
    return absl::OkStatus();
  }

  static INDEX_TYPE GetMaxWidthRowSplit(const RowPartitionTensor& row_split) {
    const Eigen::Index tensor_length = row_split.size();
    if (tensor_length == 0 || tensor_length == 1) {
      return 0;
    }
    INDEX_TYPE max_width = 0;
    for (Eigen::Index i = 0; i < tensor_length - 1; ++i) {
      const INDEX_TYPE current_width = row_split(i + 1) - row_split(i);
      if (current_width > max_width) {
        max_width = current_width;
      }
    }
    return max_width;
  }

  static INDEX_TYPE GetMaxWidthValueRowID(
      const RowPartitionTensor& value_rowids) {
    const INDEX_TYPE index_length = value_rowids.size();
    if (index_length == 0) {
      return 0;
    }
    INDEX_TYPE first_equal_index = 0;
    INDEX_TYPE first_equal_index_value = value_rowids(0);
    INDEX_TYPE max_width = 0;
    for (INDEX_TYPE i = 1; i < index_length; ++i) {
      const INDEX_TYPE value = value_rowids(i);
      if (value != first_equal_index_value) {
        first_equal_index_value = value;
        max_width = std::max(i - first_equal_index, max_width);
        first_equal_index = i;
      }
    }
    return std::max(index_length - first_equal_index, max_width);
  }

  absl::Status CalculateOutputSize(INDEX_TYPE first_dim, OpKernelContext* c,
                                   vector<INDEX_TYPE>* result) {
    TensorShapeProto value_shape_proto;
    c->input(kValueInputIndex).shape().AsProto(&value_shape_proto);

    TensorShapeProto default_value_shape_proto;
    c->input(kDefaultValueInputIndex)
        .shape()
        .AsProto(&default_value_shape_proto);

    TensorShapeProto output_shape_proto;
    TF_RETURN_IF_ERROR(ValidateDefaultValueShape(default_value_shape_proto,
                                                 value_shape_proto));

    TensorShapeProto shape_proto;
    {
      PartialTensorShape partial_tensor_shape;
      TF_RETURN_IF_ERROR(TensorShapeFromTensor(c->input(kShapeInputIndex),
                                               &partial_tensor_shape));
      partial_tensor_shape.AsProto(&shape_proto);
    }

    TF_RETURN_IF_ERROR(CombineRaggedTensorToTensorShapes(
        ragged_rank_, shape_proto, value_shape_proto, &output_shape_proto));

    result->reserve(output_shape_proto.dim_size());
    for (const TensorShapeProto::Dim& dim : output_shape_proto.dim()) {
      // The size is stored as INDEX_TYPE, so reject a size that would be
      // narrowed to a different value instead of truncating it.
      if (dim.size() > std::numeric_limits<INDEX_TYPE>::max()) {
        return absl::InvalidArgumentError(
            absl::StrCat("Output dimension size ", dim.size(),
                         " does not fit in the index type"));
      }
      // Note that this may be -1 (if dimension size is unknown).
      result->push_back(dim.size());
    }

    if ((*result)[0] < 0) {
      (*result)[0] = first_dim;
    }
    for (int i = 1; i <= ragged_rank_; ++i) {
      if ((*result)[i] < 0) {
        TF_RETURN_IF_ERROR(GetMaxWidth(c, i, &(*result)[i]));
      }
    }
    return absl::OkStatus();
  }

  /**
   * The output_index represents the index in the output tensor
   * where the first element of a particular dimension would be written.
   * If it is -1, it indicates that the index is out of scope.
   * Example, given first_dimension = 10, first_dimension_output = 6,
   * and output_index_multiplier = 100:
   * result = [0 100 200 300 400 500 -1 -1 -1 -1]
   * If first_dimension_output = 11 instead, then:
   * result = [0 100 200 300 400 500 600 700 800 900]
   */
  void CalculateFirstParentOutputIndex(INDEX_TYPE first_dimension,
                                       INDEX_TYPE output_index_multiplier,
                                       INDEX_TYPE first_dimension_output,
                                       vector<INDEX_TYPE>* result) {
    const INDEX_TYPE min_dimension =
        std::min(first_dimension, first_dimension_output);
    result->reserve(first_dimension);
    int current_output_index = 0;
    for (INDEX_TYPE i = 0; i < min_dimension;
         ++i, current_output_index += output_index_multiplier) {
      result->push_back(current_output_index);
    }
    for (INDEX_TYPE i = min_dimension; i < first_dimension; ++i) {
      result->push_back(-1);
    }
    DCHECK_EQ(result->size(), first_dimension);
  }

  // Callers validate row_split with ValidateRowSplits before calling this
  // method. It is nonempty, nonnegative, and nondecreasing.
  absl::Status CalculateOutputIndexRowSplit(
      const RowPartitionTensor& row_split,
      const vector<INDEX_TYPE>& parent_output_index,
      INDEX_TYPE output_index_multiplier, INDEX_TYPE output_size,
      vector<INDEX_TYPE>* result) {
    const Eigen::Index row_split_size = row_split.size();
    result->reserve(row_split(row_split_size - 1));
    for (Eigen::Index i = 0; i < row_split_size - 1; ++i) {
      const INDEX_TYPE row_length = row_split(i + 1) - row_split(i);
      INDEX_TYPE real_length = std::min(output_size, row_length);
      INDEX_TYPE parent_output_index_current = parent_output_index[i];

      if (parent_output_index_current == -1) {
        real_length = 0;
      }
      for (INDEX_TYPE j = 0; j < real_length; ++j) {
        result->push_back(parent_output_index_current);
        parent_output_index_current += output_index_multiplier;
      }
      for (INDEX_TYPE j = 0; j < row_length - real_length; ++j) {
        result->push_back(-1);
      }
    }
    if (result->size() != row_split(row_split_size - 1)) {
      return absl::InvalidArgumentError("Invalid row split size.");
    }

    return absl::OkStatus();
  }

  // Calculate the output index of the first element of a list.
  // The parent_output_index is the same computation for the previous list.
  // -1 indicates an element or list that is out of range.
  // The output_index_multiplier is the number of output indices one moves
  // forward for each column.
  // E.g., given:
  // value_rowids:[0 1 2 2 2 3 5 5 6]
  // parent_output_index:[1000 1100 2000 2100 -1 3000 4000]
  // output_index_multiplier: 10
  // output_size: 2
  // You get:
  // result = [1000 1100 2000 2010 -1 2100 -1 -1 3000]
  // result[0] = parent_output_index[value_rowids[0]]
  // result[1] = parent_output_index[value_rowids[1]]
  // result[2] = parent_output_index[value_rowids[2]]
  // result[3] = parent_output_index[value_rowids[2] + 10]
  // result[4] = -1 because it is the third element the size is 2.
  // result[5] = parent_output_index[value_rowids[3]]
  // result[6] = -1 because parent_output_index[value_rowids[6]] == -1
  // result[7] = -1 because parent_output_index[value_rowids[6]] == -1
  // result[8] = parent_output_index[value_rowids[7]]
  absl::Status CalculateOutputIndexValueRowID(
      const RowPartitionTensor& value_rowids,
      const vector<INDEX_TYPE>& parent_output_index,
      INDEX_TYPE output_index_multiplier, INDEX_TYPE output_size,
      vector<INDEX_TYPE>* result) {
    const INDEX_TYPE index_size = value_rowids.size();
    result->reserve(index_size);
    if (index_size == 0) {
      return absl::OkStatus();
    }

    INDEX_TYPE current_output_column = 0;
    INDEX_TYPE current_value_rowid = value_rowids(0);

    if (current_value_rowid < 0 ||
        current_value_rowid >=
            static_cast<INDEX_TYPE>(parent_output_index.size())) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Got current_value_rowid=", current_value_rowid,
          " which is not in [0, ", parent_output_index.size(), ")"));
    }

    INDEX_TYPE current_output_index = parent_output_index[current_value_rowid];
    result->push_back(current_output_index);
    for (INDEX_TYPE i = 1; i < index_size; ++i) {
      INDEX_TYPE next_value_rowid = value_rowids(i);
      if (next_value_rowid < current_value_rowid) {
        return absl::InvalidArgumentError(
            absl::StrCat("value_rowids must be monotonically "
                         "increasing, but got ",
                         next_value_rowid, " after ", current_value_rowid));
      }
      if (next_value_rowid == current_value_rowid) {
        if (current_output_index >= 0) {
          ++current_output_column;
          if (current_output_column < output_size) {
            current_output_index += output_index_multiplier;
          } else {
            current_output_index = -1;
          }
        }
      } else {
        current_output_column = 0;
        current_value_rowid = next_value_rowid;

        if (next_value_rowid >= parent_output_index.size()) {
          return absl::InvalidArgumentError(absl::StrCat(
              "Got next_value_rowid=", next_value_rowid,
              " which is not less than ", parent_output_index.size()));
        }

        current_output_index = parent_output_index[next_value_rowid];
      }
      result->push_back(current_output_index);
    }

    if (result->size() != value_rowids.size()) {
      return absl::InvalidArgumentError("Invalid row ids.");
    }

    return absl::OkStatus();
  }

  absl::Status CalculateOutputIndex(
      OpKernelContext* context, int dimension,
      const vector<INDEX_TYPE>& parent_output_index,
      INDEX_TYPE output_index_multiplier, INDEX_TYPE output_size,
      vector<INDEX_TYPE>* result) {
    const RowPartitionTensor row_partition_tensor =
        GetRowPartitionTensor(context, dimension);
    auto partition_type = GetRowPartitionTypeByDimension(dimension);
    switch (partition_type) {
      case RowPartitionType::VALUE_ROWIDS:
        return CalculateOutputIndexValueRowID(
            row_partition_tensor, parent_output_index, output_index_multiplier,
            output_size, result);
      case RowPartitionType::ROW_SPLITS:
        if (row_partition_tensor.size() - 1 >
            static_cast<Eigen::Index>(parent_output_index.size())) {
          return absl::InvalidArgumentError(
              absl::StrCat("Row partition size is greater than output size: ",
                           row_partition_tensor.size() - 1, " > ",
                           parent_output_index.size()));
        }
        return CalculateOutputIndexRowSplit(
            row_partition_tensor, parent_output_index, output_index_multiplier,
            output_size, result);
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Unsupported partition type:",
                         RowPartitionTypeToString(partition_type)));
    }
  }

  absl::Status GetFirstDimensionSize(OpKernelContext* context,
                                     INDEX_TYPE* result) {
    const Tensor& first_partition_tensor =
        context->input(kFirstPartitionInputIndex);
    if (row_partition_types_.empty()) {
      return absl::InvalidArgumentError("No row_partition_types given.");
    }
    const RowPartitionType first_partition_type = row_partition_types_[0];
    switch (first_partition_type) {
      case RowPartitionType::FIRST_DIM_SIZE:
        if (!TensorShapeUtils::IsScalar(first_partition_tensor.shape())) {
          return absl::InvalidArgumentError(absl::StrCat(
              "First row partition tensor of type FIRST_DIM_SIZE must be a "
              "scalar, got shape ",
              first_partition_tensor.shape().DebugString()));
        }
        *result = first_partition_tensor.scalar<INDEX_TYPE>()();
        if (*result < 0) {
          return absl::InvalidArgumentError(absl::StrCat(
              "First dimension size must be non-negative, got ", *result));
        }
        return absl::OkStatus();
      case RowPartitionType::VALUE_ROWIDS:
        return absl::InvalidArgumentError(
            "Cannot handle VALUE_ROWIDS in first dimension.");
      case RowPartitionType::ROW_SPLITS:
        if (!TensorShapeUtils::IsVector(first_partition_tensor.shape())) {
          return absl::InvalidArgumentError(absl::StrCat(
              "First row partition tensor of type ROW_SPLITS must be a 1D "
              "vector, got shape ",
              first_partition_tensor.shape().DebugString()));
        }
        *result = first_partition_tensor.shape().dim_size(0) - 1;
        return absl::OkStatus();
      default:
        return absl::InvalidArgumentError(
            absl::StrCat("Cannot handle type ",
                         RowPartitionTypeToString(first_partition_type)));
    }
  }

  void Compute(OpKernelContext* context) override {
    const int num_partitions =
        context->num_inputs() - kFirstPartitionInputIndex;
    OP_REQUIRES(
        context,
        ragged_rank_ >= 1 &&
            num_partitions == static_cast<int>(row_partition_types_.size()),
        absl::InvalidArgumentError(
            absl::StrCat("Expected ", row_partition_types_.size(),
                         " row partition tensors and ragged rank >= 1, got ",
                         num_partitions)));
    for (int i = 0; i < num_partitions; ++i) {
      const Tensor& t = context->input(kFirstPartitionInputIndex + i);
      const bool is_dim_size =
          row_partition_types_[i] == RowPartitionType::FIRST_DIM_SIZE;
      OP_REQUIRES(context,
                  is_dim_size ? TensorShapeUtils::IsScalar(t.shape())
                              : TensorShapeUtils::IsVector(t.shape()),
                  absl::InvalidArgumentError(absl::StrCat(
                      "Row partition tensor ", i, " of type ",
                      RowPartitionTypeToString(row_partition_types_[i]),
                      " has invalid shape ", t.shape().DebugString())));
      // Partition sizes are read into INDEX_TYPE, so they must fit in it.
      OP_REQUIRES(context,
                  t.NumElements() <= std::numeric_limits<INDEX_TYPE>::max(),
                  absl::InvalidArgumentError(absl::StrCat(
                      "Row partition tensor ", i, " has ", t.NumElements(),
                      " elements, which exceeds the index type range")));
    }

    INDEX_TYPE first_dimension;
    const Tensor& first_partition_tensor =
        context->input(kFirstPartitionInputIndex);
    OP_REQUIRES(
        context, first_partition_tensor.NumElements() > 0,
        absl::InvalidArgumentError("Invalid first partition input. Tensor "
                                   "requires at least one element."));
    const Tensor& values = context->input(kValueInputIndex);
    OP_REQUIRES(context, values.dims() >= 1,
                absl::InvalidArgumentError(
                    absl::StrCat("values must have rank at least 1, got shape ",
                                 values.shape().DebugString())));
    const int64_t nvals = values.dim_size(0);
    // Validate before runtime width and output-index calculations subtract
    // adjacent row-split entries or reserve storage from the final entry.
    for (int dimension = 0; dimension < ragged_rank_; ++dimension) {
      if (GetRowPartitionTypeByDimension(dimension) ==
          RowPartitionType::ROW_SPLITS) {
        OP_REQUIRES_OK(context, ValidateRowSplits(
                                    GetRowPartitionTensor(context, dimension)));
      }
    }
    for (int dimension = 0; dimension < ragged_rank_; ++dimension) {
      if (GetRowPartitionTypeByDimension(dimension) ==
          RowPartitionType::ROW_SPLITS) {
        const RowPartitionTensor row_split =
            GetRowPartitionTensor(context, dimension);
        const int64_t row_partition_size =
            static_cast<int64_t>(row_split(row_split.size() - 1));
        if (dimension + 1 < ragged_rank_ &&
            GetRowPartitionTypeByDimension(dimension + 1) ==
                RowPartitionType::ROW_SPLITS) {
          const RowPartitionTensor next_row_split =
              GetRowPartitionTensor(context, dimension + 1);
          const int64_t next_partition_size =
              static_cast<int64_t>(next_row_split.size() - 1);
          OP_REQUIRES(context, row_partition_size == next_partition_size,
                      errors::InvalidArgument(
                          "Row partition size (", row_partition_size,
                          ") does not match the next row partition size (",
                          next_partition_size, ")"));
        }
        if (dimension + 1 == ragged_rank_) {
          OP_REQUIRES(context, row_partition_size <= nvals,
                      errors::InvalidArgument(
                          "Row partition size (", row_partition_size,
                          ") exceeds the number of values (", nvals, ")"));
        }
      }
    }
    OP_REQUIRES_OK(context, GetFirstDimensionSize(context, &first_dimension));
    vector<INDEX_TYPE> output_size;
    OP_REQUIRES_OK(context,
                   CalculateOutputSize(first_dimension, context, &output_size));
    // Full size of the tensor.
    TensorShape output_shape;
    OP_REQUIRES_OK(context,
                   TensorShapeUtils::MakeShape(output_size, &output_shape));
    // SetOutput computes element offsets in INDEX_TYPE, so the element count
    // must fit in INDEX_TYPE. This is checked before anything is allocated.
    const int64_t num_elements = output_shape.num_elements();
    OP_REQUIRES(context, num_elements < std::numeric_limits<INDEX_TYPE>::max(),
                absl::InvalidArgumentError(absl::StrCat(
                    "Output has ", num_elements,
                    " elements, which exceeds the index type range")));
    // The products below are only computed for a non-empty output. Then every
    // dimension is positive and num_elements fits in INDEX_TYPE, so each
    // product is at most num_elements. For an empty output, multiplier and
    // full_size stay zero and are not read.
    vector<INDEX_TYPE> multiplier;
    multiplier.resize(ragged_rank_ + 1);
    INDEX_TYPE full_size = 0;
    if (num_elements > 0) {
      multiplier[multiplier.size() - 1] = 1;
      for (int i = multiplier.size() - 2; i >= 0; --i) {
        multiplier[i] = multiplier[i + 1] * output_size[i + 1];
      }
      full_size = multiplier[0] * output_size[0];
    }
    Tensor* output_tensor = nullptr;

    OP_REQUIRES_OK(context,
                   context->allocate_output(0, output_shape, &output_tensor));
    if (full_size > 0) {
      vector<INDEX_TYPE> output_index, new_output_index;
      output_index.reserve(nvals);
      new_output_index.reserve(nvals);

      CalculateFirstParentOutputIndex(first_dimension, multiplier[0],
                                      output_size[0], &output_index);
      for (int i = 1; i <= ragged_rank_; ++i) {
        OP_REQUIRES_OK(context, CalculateOutputIndex(
                                    context, i - 1, output_index, multiplier[i],
                                    output_size[i], &new_output_index));
        output_index.swap(new_output_index);
        new_output_index.clear();
      }

      // Validate that row_splits do not reference beyond the values tensor.
      OP_REQUIRES(context, static_cast<int64_t>(output_index.size()) <= nvals,
                  errors::InvalidArgument(
                      "Row partition size (", output_index.size(),
                      ") exceeds the number of values (", nvals, ")"));

      // The INDEX_TYPE loop counter in SetOutput runs up to
      // output_index.size() and is then incremented once more.
      OP_REQUIRES(
          context,
          static_cast<int64_t>(output_index.size()) <
              static_cast<int64_t>(std::numeric_limits<INDEX_TYPE>::max()),
          absl::InvalidArgumentError(
              absl::StrCat("Row partition size (", output_index.size(),
                           ") exceeds the index type range")));

      SetOutput(context, ragged_rank_, output_index, output_tensor);
    }
  }
  virtual void SetOutput(OpKernelContext* context, int ragged_rank,
                         const vector<INDEX_TYPE>& output_index,
                         Tensor* output_tensor) = 0;

 private:
  vector<RowPartitionType> row_partition_types_;
  int ragged_rank_;
};

template <typename VALUE_TYPE, typename INDEX_TYPE>
void slow_copy_array(VALUE_TYPE* dst, const VALUE_TYPE* src, INDEX_TYPE size) {
  for (INDEX_TYPE index = 0; index < size; ++index) {
    dst[index] = src[index];
  }
}

template <typename VALUE_TYPE, typename INDEX_TYPE>
void copy_array(VALUE_TYPE* dst, const VALUE_TYPE* src, INDEX_TYPE size) {
  memcpy(dst, src, size * sizeof(VALUE_TYPE));
}

template <>
void copy_array<tstring, int64_t>(tstring* dst, const tstring* src,
                                  int64_t size) {
  slow_copy_array(dst, src, size);
}

template <>
void copy_array<tstring, int32_t>(tstring* dst, const tstring* src,
                                  int32_t size) {
  slow_copy_array(dst, src, size);
}

// If we don't specialize for Eigen::half, we get:
// undefined behavior, destination object type 'Eigen::half'
// is not TriviallyCopyable
template <>
void copy_array<Eigen::half, int64_t>(Eigen::half* dst, const Eigen::half* src,
                                      int64_t size) {
  slow_copy_array(dst, src, size);
}

template <>
void copy_array<Eigen::half, int32_t>(Eigen::half* dst, const Eigen::half* src,
                                      int32_t size) {
  slow_copy_array(dst, src, size);
}

template <typename VALUE_TYPE, typename INDEX_TYPE>
class RaggedTensorToTensorOp : public RaggedTensorToTensorBaseOp<INDEX_TYPE> {
 public:
  explicit RaggedTensorToTensorOp(OpKernelConstruction* context)
      : RaggedTensorToTensorBaseOp<INDEX_TYPE>(context) {}

  void SetOutput(OpKernelContext* context, int ragged_rank,
                 const vector<INDEX_TYPE>& output_index,
                 Tensor* output_tensor) override {
    // Note: it's ok to use OP_REQUIRES_OK (rather than TF_RETURN_IF_ERROR)
    // in this function, but only because it's the last thing we do before
    // returning from Compute().

    if (output_tensor->NumElements() == 0) return;

    const auto& values_tensor = context->input(kValueInputIndex);
    const VALUE_TYPE* values_base = values_tensor.flat<VALUE_TYPE>().data();
    const auto& default_value_tensor = context->input(kDefaultValueInputIndex);
    VALUE_TYPE* output_base = output_tensor->flat<VALUE_TYPE>().data();

    TensorShape element_shape = output_tensor->shape();
    element_shape.RemoveDimRange(0, ragged_rank + 1);
    int value_element_size = element_shape.num_elements();
    size_t output_index_size = output_index.size();

    // Validate that output_index (derived from row_splits) does not reference
    // more values than the values tensor actually contains. Without this check,
    // the copy below would read past the values buffer into adjacent heap
    // memory.
    const int64_t num_values = values_tensor.dim_size(0);
    OP_REQUIRES(context, static_cast<int64_t>(output_index_size) <= num_values,
                absl::InvalidArgumentError(absl::StrCat(
                    "row_partition_tensors indicate ", output_index_size,
                    " values, but the values tensor has only ", num_values,
                    " values")));

    // Broadcast the default value to value_element_size.  (We can skip this
    // if default_value_tensor.NumElements() == 1, since we use std::fill
    // when that's true.)
    const VALUE_TYPE* default_value =
        default_value_tensor.flat<VALUE_TYPE>().data();
    Tensor bcast_default;  // Temporary tensor for result of broadcast
    if (default_value_tensor.NumElements() != value_element_size &&
        default_value_tensor.NumElements() != 1) {
      const auto& src_shape = default_value_tensor.shape();
      BCast bcast(BCast::FromShape(src_shape), BCast::FromShape(element_shape),
                  /*fewer_dims_optimization=*/true);
      // Note: bcast should always be valid, since we rejected any incompatible
      // shapes when we called ValidateDefaultValueShape().
      OP_REQUIRES(
          context, bcast.IsValid(),
          absl::InvalidArgumentError("Error broadcasting default_value"));
      OP_REQUIRES_OK(context,
                     context->allocate_temp(default_value_tensor.dtype(),
                                            element_shape, &bcast_default));
      const CPUDevice& device = context->eigen_device<CPUDevice>();
      functor::BroadcastTo<CPUDevice, VALUE_TYPE>()(
          device, context, bcast_default, element_shape, default_value_tensor,
          src_shape, bcast);
      default_value = bcast_default.flat<VALUE_TYPE>().data();
    }

    // Loop through the output_index vector, finding contiguous regions that
    // should be copied.  Once we find the end of a contiguous region, copy it
    // and add any necessary padding (with default_value).
    // Destination indices are at most the element count divided by
    // value_element_size (Compute() checked the element count fits in
    // INDEX_TYPE). The bound checks below are evaluated in int64_t so that
    // (index + 1) * value_element_size cannot wrap.
    INDEX_TYPE src_start = 0;  // Start of contiguous region (in values)
    INDEX_TYPE dst_start = 0;  // Destination for contiguous region (in output)
    INDEX_TYPE dst_end = 0;    // Destination for contiguous region (in output)
    for (INDEX_TYPE src_i = 0; src_i <= output_index_size; ++src_i) {
      // dst_i is the destination where the value at src_i should be copied.
      INDEX_TYPE dst_i = src_i < output_index_size ? output_index[src_i] : -1;
      if (dst_i >= 0) {
        OP_REQUIRES(context,
                    (static_cast<int64_t>(dst_i) + 1) * value_element_size <=
                        output_tensor->NumElements(),
                    absl::InternalError(absl::StrCat(
                        "Destination index out of bounds: ", dst_i, " vs ",
                        output_tensor->NumElements() / value_element_size)));
      }

      // If we're still in a contiguous region, then update dst_end go to the
      // next src_i.
      if (dst_i == dst_end) {
        if (src_i < output_index_size) {
          OP_REQUIRES(
              context,
              (static_cast<int64_t>(dst_end) + 1) * value_element_size <=
                  output_tensor->NumElements(),
              absl::InternalError("Destination index out of bounds."));
        }
        ++dst_end;
        continue;
      }

      // We found the end of contiguous region.  This can be because we found
      // a gap (dst_i > dst_end), or a source value that shouldn't be copied
      // because it's out-of-bounds (dst_i == -1), or the end of the tensor
      // (dst_i = -1).
      if (dst_start < dst_end) {
        // Copy the contiguous region.
        // Source offsets can exceed the element count (values that are
        // dropped from the output still count), so compute them in int64_t.
        const VALUE_TYPE* src =
            values_base + static_cast<int64_t>(src_start) * value_element_size;
        VALUE_TYPE* dst = output_base + dst_start * value_element_size;
        INDEX_TYPE nvals = (dst_end - dst_start) * value_element_size;
        copy_array<VALUE_TYPE, INDEX_TYPE>(dst, src, nvals);
      }

      // Add any necessary padding (w/ default_value).
      if (src_i >= output_index_size) {
        // We reached the end of values: pad to the end of output.
        size_t output_size = output_tensor->NumElements();
        dst_i = output_size / value_element_size;
      }
      if (dst_i > dst_end) {
        OP_REQUIRES(context,
                    static_cast<int64_t>(dst_i) * value_element_size <=
                        output_tensor->NumElements(),
                    absl::InternalError("Destination index out of bounds."));
        if (default_value_tensor.NumElements() == 1) {
          std::fill(output_base + dst_end * value_element_size,
                    output_base + dst_i * value_element_size, *default_value);
          dst_end = dst_i;
        } else {
          while (dst_i > dst_end) {
            VALUE_TYPE* dst = output_base + dst_end * value_element_size;
            copy_array<VALUE_TYPE, INDEX_TYPE>(dst, default_value,
                                               value_element_size);
            ++dst_end;
          }
        }
      }

      // Update indices.
      if (dst_i < 0) {
        // src_i should be skipped -- leave it out of the contiguous region.
        src_start = src_i + 1;
        dst_start = dst_end;
      } else {
        // src_i should be copied -- include it in the contiguous region.
        if (src_i < output_index_size) {
          OP_REQUIRES(
              context,
              (static_cast<int64_t>(dst_end) + 1) * value_element_size <=
                  output_tensor->NumElements(),
              absl::InternalError("Destination index out of bounds."));
        }
        src_start = src_i;
        dst_start = dst_end;
        dst_end = dst_start + 1;
      }
    }
  }
};

#define REGISTER_CPU_KERNEL_INDEX_TYPE(value_type, index_type)       \
  REGISTER_KERNEL_BUILDER(Name("RaggedTensorToTensor")               \
                              .Device(DEVICE_CPU)                    \
                              .TypeConstraint<value_type>("T")       \
                              .TypeConstraint<index_type>("Tindex"), \
                          RaggedTensorToTensorOp<value_type, index_type>);

#define REGISTER_CPU_KERNEL(value_type)                \
  REGISTER_CPU_KERNEL_INDEX_TYPE(value_type, int64_t); \
  REGISTER_CPU_KERNEL_INDEX_TYPE(value_type, tensorflow::int32);

TF_CALL_POD_TYPES(REGISTER_CPU_KERNEL);
TF_CALL_string(REGISTER_CPU_KERNEL);
TF_CALL_QUANTIZED_TYPES(REGISTER_CPU_KERNEL);
TF_CALL_quint16(REGISTER_CPU_KERNEL);
TF_CALL_qint16(REGISTER_CPU_KERNEL);

#undef REGISTER_CPU_KERNEL

}  // namespace
}  // namespace tensorflow
