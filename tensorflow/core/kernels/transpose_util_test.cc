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

#define EIGEN_USE_THREADS

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/ops_util.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/framework/types.h"
#include "tensorflow/core/framework/types.pb.h"
#include "tensorflow/core/kernels/transpose_functor.h"
#include "tensorflow/core/lib/core/threadpool.h"
#include "tensorflow/core/platform/env.h"
#include "tensorflow/core/platform/test.h"

namespace tensorflow {

class TransposeUtilTest : public ::testing::Test {
 protected:
  void TestDimensionReduction(const TensorShape& shape,
                              const absl::Span<const int32_t> perm,
                              const absl::Span<const int32_t> expected_perm,
                              const absl::Span<const int64_t> expected_dims) {
    internal::TransposePermsVec new_perm;
    internal::TransposeDimsVec new_dims;
    internal::ReduceTransposeDimensions(shape, perm, &new_perm, &new_dims);

    absl::Span<const int32_t> computed_perm(new_perm);
    absl::Span<const int64_t> computed_dims(new_dims);
    EXPECT_EQ(computed_perm, expected_perm);
    EXPECT_EQ(computed_dims, expected_dims);
  }
};

TEST_F(TransposeUtilTest, NormalDimensionReduction) {
  TestDimensionReduction({2, 3, 4}, {0, 2, 1}, {0, 2, 1}, {2, 3, 4});

  TestDimensionReduction({2, 3, 4}, {1, 0, 2}, {1, 0, 2}, {2, 3, 4});

  TestDimensionReduction({2, 3, 4}, {2, 1, 0}, {2, 1, 0}, {2, 3, 4});

  TestDimensionReduction({2, 3, 4, 5}, {0, 2, 3, 1}, {0, 2, 1}, {2, 3, 20});

  TestDimensionReduction({2, 3, 4, 5}, {0, 3, 1, 2}, {0, 2, 1}, {2, 12, 5});

  TestDimensionReduction({2, 3, 4, 5}, {3, 1, 2, 0}, {2, 1, 0}, {2, 12, 5});

  TestDimensionReduction({2, 3, 4, 5}, {2, 3, 1, 0}, {2, 1, 0}, {2, 3, 20});

  TestDimensionReduction({2, 3, 4, 5, 6}, {0, 2, 3, 4, 1}, {0, 2, 1},
                         {2, 3, 120});

  TestDimensionReduction({2, 3, 4, 5, 6}, {0, 4, 1, 2, 3}, {0, 2, 1},
                         {2, 60, 6});

  TestDimensionReduction({2, 3, 4, 5, 6}, {4, 1, 2, 3, 0}, {2, 1, 0},
                         {2, 60, 6});

  TestDimensionReduction({2, 3, 4, 5, 6}, {3, 4, 1, 2, 0}, {2, 1, 0},
                         {2, 12, 30});

  TestDimensionReduction({2, 3}, {1, 0}, {1, 0}, {2, 3});

  TestDimensionReduction({2, 3, 4}, {2, 0, 1}, {1, 0}, {6, 4});

  TestDimensionReduction({2, 3, 4}, {1, 2, 0}, {1, 0}, {2, 12});

  TestDimensionReduction({2, 3, 4, 5}, {2, 3, 0, 1}, {1, 0}, {6, 20});

  TestDimensionReduction({2, 3, 4, 5}, {1, 2, 3, 0}, {1, 0}, {2, 60});

  TestDimensionReduction({2, 3, 4, 5, 6}, {2, 3, 4, 0, 1}, {1, 0}, {6, 120});

  TestDimensionReduction({2, 3, 4, 5, 6}, {4, 0, 1, 2, 3}, {1, 0}, {120, 6});

  TestDimensionReduction({2, 3, 4, 5, 6}, {0, 1, 2, 3, 4}, {0}, {720});

  TestDimensionReduction({2, 3, 4, 5}, {0, 1, 2, 3}, {0}, {120});

  TestDimensionReduction({2, 3, 4}, {0, 1, 2}, {0}, {24});

  TestDimensionReduction({2, 3}, {0, 1}, {0}, {6});
}

TEST_F(TransposeUtilTest, LargeDimensionReduction) {
  TestDimensionReduction({2, 3, 4, 5, 6, 7, 8, 9, 10, 20},
                         {0, 2, 3, 4, 5, 6, 7, 8, 9, 1}, {0, 2, 1},
                         {2, 3, 12096000});
  TestDimensionReduction({2, 3, 4, 5, 6, 7, 8, 9, 10, 20},
                         {0, 1, 2, 3, 4, 5, 6, 7, 9, 8}, {0, 2, 1},
                         {362880, 10, 20});
  TestDimensionReduction({2, 3, 4, 5, 6, 7, 8, 9, 10, 20},
                         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {0}, {72576000});
}

TEST_F(TransposeUtilTest, NonSingletonDimensionAlignment) {
  // Non-singleton dims 0, 2
  EXPECT_TRUE(internal::NonSingletonDimensionsAlign({2, 1, 2}, {1, 0, 2}));
  EXPECT_TRUE(internal::NonSingletonDimensionsAlign({2, 1, 2}, {0, 2, 1}));
  EXPECT_FALSE(internal::NonSingletonDimensionsAlign({2, 1, 2}, {2, 0, 1}));
  EXPECT_FALSE(internal::NonSingletonDimensionsAlign({2, 1, 2}, {2, 1, 0}));

  // Non-singleton dims 0, 2, 4
  EXPECT_TRUE(
      internal::NonSingletonDimensionsAlign({2, 1, 2, 1, 2}, {0, 2, 4, 1, 3}));
  EXPECT_TRUE(
      internal::NonSingletonDimensionsAlign({2, 1, 2, 1, 2}, {0, 2, 1, 4, 3}));
  EXPECT_TRUE(
      internal::NonSingletonDimensionsAlign({2, 1, 2, 1, 2}, {1, 3, 0, 2, 4}));
  EXPECT_TRUE(
      internal::NonSingletonDimensionsAlign({2, 1, 2, 1, 2}, {3, 0, 1, 2, 4}));
  EXPECT_FALSE(
      internal::NonSingletonDimensionsAlign({2, 1, 2, 1, 2}, {3, 2, 0, 1, 4}));

  // Non-singleton dims 2, 4, 5
  EXPECT_TRUE(internal::NonSingletonDimensionsAlign({1, 1, 2, 1, 2, 2},
                                                    {3, 2, 1, 4, 0, 5}));
  EXPECT_TRUE(internal::NonSingletonDimensionsAlign({1, 1, 2, 1, 2, 2},
                                                    {3, 1, 0, 2, 4, 5}));
  EXPECT_TRUE(internal::NonSingletonDimensionsAlign({1, 1, 2, 1, 2, 2},
                                                    {2, 4, 5, 0, 3, 1}));
  EXPECT_FALSE(internal::NonSingletonDimensionsAlign({1, 1, 2, 1, 2, 2},
                                                     {0, 1, 5, 2, 4, 3}));
  EXPECT_FALSE(internal::NonSingletonDimensionsAlign({1, 1, 2, 1, 2, 2},
                                                     {0, 1, 2, 5, 4, 3}));
}

namespace {

using ::testing::AssertionFailure;
using ::testing::AssertionResult;
using ::testing::AssertionSuccess;

void FillDeterministicBytes(Tensor* tensor) {
  const int64_t num_elements = tensor->NumElements();
  if (num_elements == 0) return;
  char* data = const_cast<char*>(tensor->tensor_data().data());
  if (tensor->dtype() == DT_BOOL) {
    for (int64_t i = 0; i < num_elements; ++i) {
      data[i] = static_cast<char>(((i * 131 + 17) & 1) != 0 ? 1 : 0);
    }
    return;
  }
  const size_t total_bytes = tensor->tensor_data().size();
  for (size_t i = 0; i < total_bytes; ++i) {
    data[i] = static_cast<char>((i * 131 + 17) & 0xFF);
  }
}

std::string ReferenceTransposeBytes(const Tensor& in,
                                    absl::Span<const int32_t> perm,
                                    const TensorShape& out_shape) {
  const int64_t num_elements = in.NumElements();
  const size_t elem_size = static_cast<size_t>(DataTypeSize(in.dtype()));
  std::string expected(static_cast<size_t>(num_elements) * elem_size, '\0');
  if (num_elements == 0) return expected;

  const char* in_data = in.tensor_data().data();
  const int ndims = in.dims();
  if (ndims == 0) {
    std::memcpy(expected.data(), in_data, elem_size);
    return expected;
  }

  const absl::InlinedVector<int64_t, 8> in_strides =
      ComputeStride<int64_t>(in.shape());
  const absl::InlinedVector<int64_t, 8> out_strides =
      ComputeStride<int64_t>(out_shape);
  for (int64_t out_idx = 0; out_idx < num_elements; ++out_idx) {
    int64_t rem = out_idx;
    int64_t in_idx = 0;
    for (int i = 0; i < ndims; ++i) {
      const int64_t coord = rem / out_strides[i];
      rem -= coord * out_strides[i];
      in_idx += coord * in_strides[perm[i]];
    }
    std::memcpy(expected.data() + static_cast<size_t>(out_idx) * elem_size,
                in_data + static_cast<size_t>(in_idx) * elem_size, elem_size);
  }
  return expected;
}

AssertionResult VerifyDoTranspose(const Eigen::ThreadPoolDevice& dev,
                                  DataType dtype, const TensorShape& in_shape,
                                  absl::Span<const int32_t> perm) {
  TensorShape out_shape;
  for (int32_t p : perm) {
    out_shape.AddDim(in_shape.dim_size(p));
  }
  Tensor in(dtype, in_shape);
  FillDeterministicBytes(&in);
  Tensor out(dtype, out_shape);
  if (out.NumElements() > 0) {
    std::memset(const_cast<char*>(out.tensor_data().data()), 0xA5,
                out.tensor_data().size());
  }

  const absl::Status status = DoTranspose(dev, in, perm, &out);
  if (!status.ok()) {
    return AssertionFailure()
           << "DoTranspose failed for dtype=" << DataTypeString(dtype)
           << " shape=" << in_shape.DebugString() << " perm={"
           << absl::StrJoin(perm, ",") << "}: " << status;
  }

  const std::string expected = ReferenceTransposeBytes(in, perm, out_shape);
  if (out.tensor_data() != expected) {
    return AssertionFailure()
           << "Output mismatch for dtype=" << DataTypeString(dtype)
           << " shape=" << in_shape.DebugString() << " perm={"
           << absl::StrJoin(perm, ",") << "}";
  }
  return AssertionSuccess();
}

AssertionResult VerifyDoMatrixTranspose(const Eigen::ThreadPoolDevice& dev,
                                        DataType dtype,
                                        const TensorShape& in_shape) {
  const int ndims = in_shape.dims();
  std::vector<int32_t> perm(ndims);
  for (int i = 0; i < ndims; ++i) perm[i] = i;
  if (ndims >= 2) {
    std::swap(perm[ndims - 2], perm[ndims - 1]);
  }
  TensorShape out_shape;
  for (int32_t p : perm) {
    out_shape.AddDim(in_shape.dim_size(p));
  }
  Tensor in(dtype, in_shape);
  FillDeterministicBytes(&in);
  Tensor out(dtype, out_shape);
  if (out.NumElements() > 0) {
    std::memset(const_cast<char*>(out.tensor_data().data()), 0x5A,
                out.tensor_data().size());
  }

  const absl::Status status = DoMatrixTranspose(dev, in, &out);
  if (!status.ok()) {
    return AssertionFailure()
           << "DoMatrixTranspose failed for dtype=" << DataTypeString(dtype)
           << " shape=" << in_shape.DebugString() << ": " << status;
  }

  const std::string expected = ReferenceTransposeBytes(in, perm, out_shape);
  if (out.tensor_data() != expected) {
    return AssertionFailure()
           << "DoMatrixTranspose mismatch for dtype=" << DataTypeString(dtype)
           << " shape=" << in_shape.DebugString();
  }
  return AssertionSuccess();
}

TEST(TransposeCpuFunctorTest, AllSmallDtypes1TAnd8T) {
  const std::vector<DataType> dtypes = {
      DT_UINT8,  DT_INT8,  DT_BOOL, DT_FLOAT8_E4M3FN,
      DT_UINT16, DT_INT16, DT_HALF, DT_BFLOAT16,
  };
  struct Case {
    TensorShape shape;
    std::vector<int32_t> perm;
  };
  const std::vector<Case> cases = {
      {TensorShape({35, 33}), {1, 0}},
      {TensorShape({3, 19, 23}), {0, 2, 1}},
      {TensorShape({2, 12, 11, 13}), {2, 0, 3, 1}},
      {TensorShape({2, 9, 11, 13}), {2, 0, 3, 1}},
  };
  for (int num_threads : {1, 8}) {
    thread::ThreadPool pool(Env::Default(), "test", num_threads);
    Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), num_threads);
    for (DataType dtype : dtypes) {
      for (const Case& c : cases) {
        SCOPED_TRACE(absl::StrCat("threads=", num_threads));
        EXPECT_TRUE(VerifyDoTranspose(dev, dtype, c.shape, c.perm));
      }
    }
  }
}

TEST(TransposeCpuFunctorTest, RanksZeroThroughTen) {
  struct Case {
    TensorShape shape;
    std::vector<int32_t> perm;
  };
  const std::vector<Case> cases = {
      {TensorShape({}), {}},
      {TensorShape({1030}), {0}},
      {TensorShape({33, 35}), {1, 0}},
      {TensorShape({12, 11, 13}), {2, 1, 0}},
      {TensorShape({2, 9, 11, 13}), {1, 3, 0, 2}},
      {TensorShape({2, 3, 9, 2, 11}), {3, 0, 4, 1, 2}},
      {TensorShape({2, 2, 12, 2, 2, 11}), {4, 1, 5, 0, 3, 2}},
      {TensorShape({2, 2, 2, 12, 2, 2, 11}), {5, 0, 6, 2, 4, 1, 3}},
      {TensorShape({2, 2, 2, 2, 12, 2, 2, 11}), {6, 1, 7, 0, 5, 3, 2, 4}},
      {TensorShape({2, 2, 2, 2, 2, 12, 2, 2, 11}), {7, 0, 8, 2, 6, 1, 4, 3, 5}},
      {TensorShape({2, 2, 2, 2, 2, 2, 12, 2, 2, 11}),
       {8, 1, 9, 0, 7, 3, 5, 2, 4, 6}},
  };
  for (int num_threads : {1, 8}) {
    thread::ThreadPool pool(Env::Default(), "test", num_threads);
    Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), num_threads);
    for (DataType dtype : {DT_UINT8, DT_UINT16}) {
      for (const Case& c : cases) {
        SCOPED_TRACE(absl::StrCat("threads=", num_threads));
        EXPECT_TRUE(VerifyDoTranspose(dev, dtype, c.shape, c.perm));
      }
    }
  }
}

TEST(TransposeCpuFunctorTest, NonInvolutionsAndInterleavedSingletons) {
  struct Case {
    TensorShape shape;
    std::vector<int32_t> perm;
  };
  const std::vector<Case> cases = {
      {TensorShape({5, 9, 11, 13}), {2, 0, 3, 1}},
      {TensorShape({5, 9, 11, 13}), {1, 3, 0, 2}},
      {TensorShape({7, 19, 31, 13}), {2, 0, 3, 1}},
      {TensorShape({4, 1, 5, 1, 6, 1, 9}), {4, 5, 6, 1, 0, 2, 3}},
      {TensorShape({1, 33, 1, 35, 1}), {3, 2, 1, 4, 0}},
      {TensorShape({1, 1, 1088, 1}), {3, 2, 1, 0}},
  };
  for (int num_threads : {1, 8}) {
    thread::ThreadPool pool(Env::Default(), "test", num_threads);
    Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), num_threads);
    for (DataType dtype : {DT_UINT8, DT_UINT16}) {
      for (const Case& c : cases) {
        SCOPED_TRACE(absl::StrCat("threads=", num_threads));
        EXPECT_TRUE(VerifyDoTranspose(dev, dtype, c.shape, c.perm));
      }
    }
  }
}

TEST(TransposeCpuFunctorTest, BoundarySizes1TAnd8T) {
  const std::vector<int64_t> sizes = {7,  8,  9,  13, 19, 31,
                                      32, 33, 35, 63, 64, 65};
  const std::vector<int32_t> perm = {1, 0};
  for (int num_threads : {1, 8}) {
    thread::ThreadPool pool(Env::Default(), "test", num_threads);
    Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), num_threads);
    for (DataType dtype : {DT_UINT8, DT_UINT16}) {
      for (int64_t s : sizes) {
        SCOPED_TRACE(absl::StrCat("threads=", num_threads, " size=", s));
        EXPECT_TRUE(VerifyDoTranspose(dev, dtype, TensorShape({s, 151}), perm));
        EXPECT_TRUE(VerifyDoTranspose(dev, dtype, TensorShape({151, s}), perm));
      }
      EXPECT_TRUE(VerifyDoTranspose(dev, dtype, TensorShape({65, 65}), perm));
      EXPECT_TRUE(VerifyDoTranspose(dev, dtype, TensorShape({33, 65}), perm));
    }
  }
}

TEST(TransposeCpuFunctorTest, LargeMultiThreadedOddDimensions) {
  // Use >= 250k elements so Eigen's TensorCostModel (>= 100k cycles) actually
  // dispatches parallelFor across multiple worker threads with odd tail blocks.
  thread::ThreadPool pool(Env::Default(), "test_mt_large", 8);
  Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), 8);
  for (DataType dtype : {DT_UINT8, DT_UINT16}) {
    EXPECT_TRUE(
        VerifyDoTranspose(dev, dtype, TensorShape({523, 1031}), {1, 0}));
    EXPECT_TRUE(VerifyDoTranspose(dev, dtype, TensorShape({7, 19, 31, 67}),
                                  {2, 0, 3, 1}));
  }
}

TEST(TransposeCpuFunctorTest, FallbackCasesAndAliasing) {
  struct Case {
    TensorShape shape;
    std::vector<int32_t> perm;
  };
  const std::vector<Case> cases = {
      // Kind::Linear (innermost dim contiguous in both input and output),
      // including trailing singleton >= 1024.
      {TensorShape({16, 16, 16}), {1, 0, 2}},
      {TensorShape({16, 16, 16, 1}), {1, 0, 2, 3}},
      // Identity permutations (< 1024 and >= 1024).
      {TensorShape({16, 16}), {0, 1}},
      {TensorShape({32, 32}), {0, 1}},
      {TensorShape({4, 8, 12}), {0, 1, 2}},
      // Empty tensors (n == 0).
      {TensorShape({0, 16}), {1, 0}},
      {TensorShape({8, 0, 16}), {2, 0, 1}},
      // Small inner dims (< 1024 and >= 1024 to exercise TryTransposeHighway
      // dim < kTile fallback).
      {TensorShape({1, 16, 16, 3}), {0, 3, 1, 2}},
      {TensorShape({1, 3, 16, 16}), {0, 2, 3, 1}},
      {TensorShape({1, 32, 32, 3}), {0, 3, 1, 2}},
      {TensorShape({1, 3, 32, 32}), {0, 2, 3, 1}},
      {TensorShape({8, 7}), {1, 0}},
      {TensorShape({7, 8}), {1, 0}},
      {TensorShape({7, 160}), {1, 0}},
      {TensorShape({160, 7}), {1, 0}},
      // Small non-multiple planes with > 2x clamped end-tile overlap.
      {TensorShape({9, 4096, 9}), {2, 1, 0}},
      {TensorShape({10, 100, 10}), {2, 1, 0}},
      {TensorShape({1000, 9, 9}), {0, 2, 1}},
  };
  for (int num_threads : {1, 8}) {
    thread::ThreadPool pool(Env::Default(), "test", num_threads);
    Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), num_threads);
    for (DataType dtype : {DT_UINT8, DT_UINT16}) {
      for (const Case& c : cases) {
        SCOPED_TRACE(absl::StrCat("threads=", num_threads));
        EXPECT_TRUE(VerifyDoTranspose(dev, dtype, c.shape, c.perm));
      }
      // In-place identity (src == dst).
      Tensor buf(dtype, TensorShape({16, 16}));
      FillDeterministicBytes(&buf);
      const std::string original(buf.tensor_data());
      EXPECT_EQ(DoTranspose(dev, buf, {0, 1}, &buf), absl::OkStatus());
      EXPECT_EQ(buf.tensor_data(), original);
    }
  }

  // In-place non-identity (src == dst) on 1T must fall back to Eigen rather
  // than running the overlapping-tile SIMD path. Use >= 1024 elements so the
  // SIMD overlap guard is exercised.
  thread::ThreadPool pool(Env::Default(), "test_alias", 1);
  Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), 1);
  for (DataType dtype : {DT_UINT8, DT_UINT16}) {
    Tensor actual(dtype, TensorShape({33, 33}));
    FillDeterministicBytes(&actual);
    Tensor expected(dtype, TensorShape({33, 33}));
    FillDeterministicBytes(&expected);
    EXPECT_EQ(DoTranspose(dev, actual, {1, 0}, &actual), absl::OkStatus());
    if (dtype == DT_UINT8) {
      internal::TransposeUsingEigen<Eigen::ThreadPoolDevice, uint8_t, 2>(
          dev, expected, {1, 0}, /*conjugate=*/false, &expected);
    } else {
      internal::TransposeUsingEigen<Eigen::ThreadPoolDevice, uint16_t, 2>(
          dev, expected, {1, 0}, /*conjugate=*/false, &expected);
    }
    EXPECT_EQ(actual.tensor_data(), expected.tensor_data());
  }
}

TEST(TransposeCpuFunctorTest, PartialOverlapSliceFallsBackToEigen) {
  thread::ThreadPool pool(Env::Default(), "test_partial_overlap", 1);
  Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), 1);
  const std::vector<int32_t> perm = {1, 0};
  for (DataType dtype : {DT_UINT8, DT_UINT16}) {
    // Test both src_addr < dst_addr and src_addr > dst_addr partial overlaps
    // with >= 1024 elements so the SIMD overlap check is exercised.
    for (bool reverse_order : {false, true}) {
      SCOPED_TRACE(absl::StrCat("dtype=", DataTypeString(dtype),
                                " reverse=", reverse_order));
      Tensor actual_backing(dtype, TensorShape({40, 32}));
      FillDeterministicBytes(&actual_backing);
      Tensor expected_backing(dtype, TensorShape({40, 32}));
      FillDeterministicBytes(&expected_backing);

      Tensor actual_in = reverse_order ? actual_backing.Slice(4, 36)
                                       : actual_backing.Slice(0, 32);
      Tensor actual_out = reverse_order ? actual_backing.Slice(0, 32)
                                        : actual_backing.Slice(4, 36);
      Tensor expected_in = reverse_order ? expected_backing.Slice(4, 36)
                                         : expected_backing.Slice(0, 32);
      Tensor expected_out = reverse_order ? expected_backing.Slice(0, 32)
                                          : expected_backing.Slice(4, 36);

      EXPECT_EQ(DoTranspose(dev, actual_in, perm, &actual_out),
                absl::OkStatus());
      if (dtype == DT_UINT8) {
        internal::TransposeUsingEigen<Eigen::ThreadPoolDevice, uint8_t, 2>(
            dev, expected_in, perm, /*conjugate=*/false, &expected_out);
      } else {
        internal::TransposeUsingEigen<Eigen::ThreadPoolDevice, uint16_t, 2>(
            dev, expected_in, perm, /*conjugate=*/false, &expected_out);
      }
      EXPECT_EQ(actual_backing.tensor_data(), expected_backing.tensor_data());
    }
  }
}

TEST(TransposeCpuFunctorTest, UnalignedSlice1TAnd8T) {
  const std::vector<int32_t> perm = {1, 0};
  for (int num_threads : {1, 8}) {
    thread::ThreadPool pool(Env::Default(), "test_unaligned", num_threads);
    Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), num_threads);
    for (DataType dtype : {DT_UINT8, DT_UINT16}) {
      SCOPED_TRACE(absl::StrCat("threads=", num_threads,
                                " dtype=", DataTypeString(dtype)));
      // Slicing at row 1 with odd inner dim yields >= 1024 elements and
      // byte offsets not divisible by 16 (35/70 B for in, 33/66 B for out).
      Tensor in_backing(dtype, TensorShape({34, 35}));
      FillDeterministicBytes(&in_backing);
      Tensor in = in_backing.Slice(1, 34);
      Tensor out_backing(dtype, TensorShape({36, 33}));
      std::memset(const_cast<char*>(out_backing.tensor_data().data()), 0xA5,
                  out_backing.tensor_data().size());
      Tensor out = out_backing.Slice(1, 36);

      ASSERT_NE(reinterpret_cast<uintptr_t>(in.data()) % 16, 0);
      ASSERT_NE(reinterpret_cast<uintptr_t>(out.data()) % 16, 0);
      ASSERT_GE(in.NumElements(), 1024);

      EXPECT_EQ(DoTranspose(dev, in, perm, &out), absl::OkStatus());
      const std::string expected =
          ReferenceTransposeBytes(in, perm, out.shape());
      EXPECT_EQ(out.tensor_data(), expected);
    }
  }
}

TEST(TransposeCpuFunctorTest, DoMatrixTransposeSmallDtypes) {
  const std::vector<DataType> dtypes = {
      DT_UINT8,  DT_INT8,  DT_BOOL, DT_FLOAT8_E4M3FN,
      DT_UINT16, DT_INT16, DT_HALF, DT_BFLOAT16,
  };
  const std::vector<TensorShape> shapes = {
      TensorShape({19, 35}),
      TensorShape({35, 33}),
      TensorShape({3, 33, 17}),
      TensorShape({2, 3, 9, 65}),
  };
  for (int num_threads : {1, 8}) {
    thread::ThreadPool pool(Env::Default(), "test", num_threads);
    Eigen::ThreadPoolDevice dev(pool.AsEigenThreadPool(), num_threads);
    for (DataType dtype : dtypes) {
      for (const TensorShape& shape : shapes) {
        SCOPED_TRACE(absl::StrCat("threads=", num_threads));
        EXPECT_TRUE(VerifyDoMatrixTranspose(dev, dtype, shape));
      }
    }
  }
}

}  // namespace

}  // namespace tensorflow
