# Copyright 2019 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""CSR sparse matrix tests."""

import itertools

import numpy as np

from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors
from tensorflow.python.framework import sparse_tensor
from tensorflow.python.framework import test_util
from tensorflow.python.ops import math_ops
from tensorflow.python.ops.linalg.sparse import sparse_csr_matrix_ops
from tensorflow.python.platform import test


class CSRSparseMatrixTest(test.TestCase):

  @classmethod
  def setUpClass(cls):  # pylint: disable=g-missing-super-call
    cls._gpu_available = test_util.is_gpu_available()

  @test_util.run_in_graph_and_eager_modes
  def testConstructorFromSparseTensor(self):
    if not self._gpu_available:
      return

    a_indices = np.array([[0, 0], [2, 3], [2, 4], [3, 0]])
    a_values = [1.0, 5.0, -1.0, -2.0]
    a_dense_shape = [5, 6]

    a_st = sparse_tensor.SparseTensor(a_indices, a_values, a_dense_shape)
    a_st = math_ops.cast(a_st, dtypes.float32)
    a_sm = sparse_csr_matrix_ops.CSRSparseMatrix(a_st)
    self.assertEqual(a_sm.shape, a_dense_shape)

    a_st_rt = a_sm.to_sparse_tensor()
    a_st_rt = self.evaluate(a_st_rt)

    self.assertAllEqual(a_indices, a_st_rt.indices)
    self.assertAllClose(a_values, a_st_rt.values)
    self.assertAllEqual(a_dense_shape, a_st_rt.dense_shape)

  @test_util.run_in_graph_and_eager_modes
  def testConstructorFromDenseTensorNoIndices(self):
    if not self._gpu_available:
      return

    sparsify = lambda m: m * (m > 0)
    dense_shape = [5, 7, 13]
    a_mats = sparsify(np.random.randn(*dense_shape)).astype(np.float32)

    a_sm = sparse_csr_matrix_ops.CSRSparseMatrix(a_mats)
    self.assertEqual(a_sm.shape, a_mats.shape)

    a_sm_rt = a_sm.to_dense()
    a_sm_nnz = a_sm.nnz()
    a_sm_nnz, a_sm_rt = self.evaluate([a_sm_nnz, a_sm_rt])

    # Count number of nonzero entries for each batch using bincount.
    nz = np.bincount(a_mats.nonzero()[0], minlength=a_mats.shape[0])
    self.assertAllEqual(nz, a_sm_nnz)
    self.assertAllClose(a_mats, a_sm_rt)

  @test_util.run_in_graph_and_eager_modes
  def testConstructorFromDenseTensorWithIndices(self):
    if not self._gpu_available:
      return

    dense_shape = [5, 7, 13]
    a_mats = np.random.randn(*dense_shape).astype(np.float32)
    indices = np.array([[0, 0, 0],
                        [1, 0, 0]], dtype=np.int64)

    a_sm = sparse_csr_matrix_ops.CSRSparseMatrix(a_mats, indices=indices)
    self.assertEqual(a_sm.shape, a_mats.shape)

    a_sm_st = a_sm.to_sparse_tensor()
    a_sm_st = self.evaluate(a_sm_st)

    # Count number of nonzero entries for each batch using bincount.
    self.assertAllEqual(indices, a_sm_st.indices)
    self.assertAllEqual(dense_shape, a_sm.shape)
    self.assertAllEqual(dense_shape, a_sm_st.dense_shape)
    self.assertAllClose([a_mats[tuple(x)] for x in indices], a_sm_st.values)

  @test_util.run_in_graph_and_eager_modes
  def testConj(self):
    if not self._gpu_available:
      return

    sparsify = lambda m: m * (m.real > 0)
    dense_shape = [5, 7, 13]
    a_mats = sparsify(
        (np.random.randn(*dense_shape) + 1.j * np.random.randn(*dense_shape))
        .astype(np.complex64))
    a_sm = sparse_csr_matrix_ops.CSRSparseMatrix(a_mats)
    a_sm_conj = a_sm.conj()
    self.assertIsInstance(a_sm_conj, sparse_csr_matrix_ops.CSRSparseMatrix)
    a_sm_conj_dense = a_sm_conj.to_dense()
    a_sm_conj_dense = self.evaluate(a_sm_conj_dense)
    self.assertAllClose(a_mats.conj(), a_sm_conj_dense)

  @test_util.run_in_graph_and_eager_modes
  def testTranspose(self):
    if not self._gpu_available:
      return

    for conjugate in False, True:
      sparsify = lambda m: m * (m > 0)
      dense_shape = [5, 7, 13]
      a_mats = sparsify((np.random.randn(*dense_shape) +
                         1.j * np.random.randn(*dense_shape))).astype(
                             np.complex64)
      expected = np.transpose(a_mats, (0, 2, 1))
      if conjugate:
        expected = np.conj(expected)
      a_sm = sparse_csr_matrix_ops.CSRSparseMatrix(a_mats)
      if conjugate:
        a_sm_t = a_sm.hermitian_transpose()
      else:
        a_sm_t = a_sm.transpose()
      self.assertIsInstance(a_sm_t, sparse_csr_matrix_ops.CSRSparseMatrix)
      a_sm_t_dense = a_sm_t.to_dense()
      a_sm_t_dense = self.evaluate(a_sm_t_dense)
      self.assertAllClose(expected, a_sm_t_dense)

  @test_util.run_in_graph_and_eager_modes
  def testSparseMatrixAddComplex(self):
    # Complex SparseMatrixAdd GPU kernels are registered only for CUDA.
    if not self._gpu_available or test.is_built_with_rocm():
      return
    indices = np.array([[0, 0], [1, 1]], dtype=np.int64)
    for dtype in (np.complex64, np.complex128):
      a_dense = np.array([[1 + 1j, 0], [0, 3 - 2j]], dtype=dtype)
      b_dense = np.array([[2 - 1j, 0], [0, 4 + 5j]], dtype=dtype)
      alpha = dtype(2 + 1j)
      beta = dtype(3 - 1j)
      a = sparse_csr_matrix_ops.dense_to_csr_sparse_matrix(
          dense_input=a_dense, indices=indices
      )
      b = sparse_csr_matrix_ops.dense_to_csr_sparse_matrix(
          dense_input=b_dense, indices=indices
      )
      c = sparse_csr_matrix_ops.sparse_matrix_add(
          a=a, b=b, alpha=alpha, beta=beta
      )
      result = sparse_csr_matrix_ops.csr_sparse_matrix_to_dense(
          sparse_input=c, type=dtypes.as_dtype(dtype)
      )
      self.assertAllClose(
          alpha * a_dense + beta * b_dense,
          self.evaluate(result),
      )

  @test_util.run_in_graph_and_eager_modes
  def testSparseTensorConversionInvalidInputShapes(self):
    values = constant_op.constant(0.554979503, shape=[5], dtype=dtypes.float32)
    with self.assertRaisesRegex(
        (ValueError, errors.InvalidArgumentError), "must be rank 1"
    ):
      indices = constant_op.constant(0, shape=[5, 2], dtype=dtypes.int64)
      dense_shape = constant_op.constant(53, shape=[], dtype=dtypes.int64)
      csr = sparse_csr_matrix_ops.sparse_tensor_to_csr_sparse_matrix(
          indices=indices, values=values, dense_shape=dense_shape
      )
      self.evaluate(csr)

    with self.assertRaisesRegex(
        (ValueError, errors.InvalidArgumentError), "must be rank 2"
    ):
      indices = constant_op.constant(0, shape=[5], dtype=dtypes.int64)
      dense_shape = constant_op.constant(53, shape=[1], dtype=dtypes.int64)
      csr = sparse_csr_matrix_ops.sparse_tensor_to_csr_sparse_matrix(
          indices=indices, values=values, dense_shape=dense_shape
      )
      self.evaluate(csr)

    int32max = 2**31 - 1
    with self.assertRaisesRegex(
        (ValueError, errors.InvalidArgumentError),
        "dense_shape dimensions must be < Int32Max",
    ):
      indices = constant_op.constant(0, shape=[5, 3], dtype=dtypes.int64)
      dense_shape = constant_op.constant(
          [int32max, 1, 1], shape=[3], dtype=dtypes.int64
      )
      csr = sparse_csr_matrix_ops.sparse_tensor_to_csr_sparse_matrix(
          indices=indices, values=values, dense_shape=dense_shape
      )
      self.evaluate(csr)

    with self.assertRaisesRegex(
        (ValueError, errors.InvalidArgumentError),
        r"row_pointers size .* must be <= Int32Max",
    ):
      indices = constant_op.constant(0, shape=[5, 3], dtype=dtypes.int64)
      dense_shape = constant_op.constant(
          [(int32max // 2), 10, 1], shape=[3], dtype=dtypes.int64
      )
      csr = sparse_csr_matrix_ops.sparse_tensor_to_csr_sparse_matrix(
          indices=indices, values=values, dense_shape=dense_shape
      )
      self.evaluate(csr)

    # Negative and too large dense_shape dimensions, using empty SparseTensors.
    for dense_shape, error_regex in [
        # (num_rows + 1) * batch_size would wrap around int64 to 8.
        ([4, 0x4000000000000001, 10], "dimensions must be < Int32Max"),
        # batch_size == 0 makes the row pointers size 0 for any num_rows.
        ([0, int32max, 10], "dimensions must be < Int32Max"),
        ([2**63 - 1, 10], "dimensions must be < Int32Max"),
        ([2, int32max], "dimensions must be < Int32Max"),
        ([-1, 2, 10], "negative dimension"),
        ([0, -1, 10], "negative dimension"),
        ([2, -1], "negative dimension"),
    ]:
      with self.subTest(dense_shape=dense_shape):
        with self.assertRaisesRegex(
            (ValueError, errors.InvalidArgumentError), error_regex
        ):
          rank = len(dense_shape)
          csr = sparse_csr_matrix_ops.sparse_tensor_to_csr_sparse_matrix(
              indices=constant_op.constant(
                  0, shape=[0, rank], dtype=dtypes.int64
              ),
              values=constant_op.constant(0.0, shape=[0], dtype=dtypes.float32),
              dense_shape=constant_op.constant(dense_shape, dtype=dtypes.int64),
          )
          self.evaluate(csr)

    with self.assertRaisesRegex(
        (ValueError, errors.InvalidArgumentError),
        "Index rank .* and shape rank .* do not match",
    ):
      self.evaluate(
          sparse_csr_matrix_ops.sparse_tensor_to_csr_sparse_matrix(
              indices=[[0, 0, 0], [0, 0, 1]],
              values=[10.0, 20.0],
              dense_shape=[33, 73],
          )
      )

  @test_util.run_in_graph_and_eager_modes
  def testSparseMatrixSparseMatMulMismatchedRanks(self) -> None:
    # Both operands must have matching rank (either both 2 or both 3).
    cases = [
        ("rank2_a_rank3_b", (1, 2), (2, 2, 1000), (0, 0, 999), False, False),
        ("rank3_a_rank2_b", (2, 1, 2), (2, 2), (1, 1), False, False),
        (
            "rank2_a_rank3_b_transposed",
            (2, 1),
            (5, 2, 1000),
            (0, 0, 999),
            True,
            True,
        ),
        ("rank3_a_rank2_b_transposed", (2, 2, 1), (3, 2), (2, 0), True, True),
    ]
    for name, a_shape, b_shape, b_idx, trans_a, trans_b in cases:
      with self.subTest(name=name):
        a_dense = np.zeros(a_shape, dtype=np.float32)
        a_dense[(0,) * len(a_shape)] = 1.0
        b_dense = np.zeros(b_shape, dtype=np.float32)
        b_dense[b_idx] = 1.0
        a_sm = sparse_csr_matrix_ops.dense_to_csr_sparse_matrix(
            dense_input=a_dense,
            indices=np.zeros((1, len(a_shape)), dtype=np.int64),
        )
        b_sm = sparse_csr_matrix_ops.dense_to_csr_sparse_matrix(
            dense_input=b_dense,
            indices=np.array([b_idx], dtype=np.int64),
        )
        with self.assertRaisesRegex(
            (ValueError, errors.InvalidArgumentError),
            "Ranks of a and b must match",
        ):
          self.evaluate(
              sparse_csr_matrix_ops.sparse_matrix_sparse_mat_mul(
                  a=a_sm,
                  b=b_sm,
                  type=dtypes.float32,
                  transpose_a=trans_a,
                  transpose_b=trans_b,
              )
          )


class SparseMatrixMatmulTest(test.TestCase):

  @classmethod
  def setUpClass(cls):  # pylint: disable=g-missing-super-call
    cls._gpu_available = test_util.is_gpu_available()

  def _testSparseSparse(self, transpose_a, transpose_b, adjoint_a, adjoint_b):
    if not self._gpu_available:
      return
    sparsify = lambda m: m * (m > 0)
    dense_shape_a = [5, 13, 7] if transpose_a or adjoint_a else [5, 7, 13]
    dense_shape_b = [5, 15, 13] if transpose_b or adjoint_b else [5, 13, 15]
    dtypes_to_test = [np.float32, np.complex64, np.complex128]
    for dtype in dtypes_to_test:
      a_mats = sparsify((np.random.randn(*dense_shape_a) +
                         1.j * np.random.randn(*dense_shape_a))).astype(dtype)
      b_mats = sparsify((np.random.randn(*dense_shape_b) +
                         1.j * np.random.randn(*dense_shape_b))).astype(dtype)
      a_sm = sparse_csr_matrix_ops.CSRSparseMatrix(a_mats)
      b_sm = sparse_csr_matrix_ops.CSRSparseMatrix(b_mats)
      c_dense = test_util.matmul_without_tf32(
          a_mats,
          b_mats,
          transpose_a=transpose_a,
          transpose_b=transpose_b,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b)
      c_sm = sparse_csr_matrix_ops.matmul(
          a_sm,
          b_sm,
          transpose_a=transpose_a,
          transpose_b=transpose_b,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b)
      self.assertIsInstance(c_sm, sparse_csr_matrix_ops.CSRSparseMatrix)
      c_sm_dense = c_sm.to_dense()
      c_dense, c_sm_dense = self.evaluate([c_dense, c_sm_dense])
      self.assertAllClose(c_dense, c_sm_dense)

  @test_util.run_in_graph_and_eager_modes
  def testSparseSparse(self):
    for (t_a, t_b, adj_a, adj_b) in itertools.product(*(([False, True],) * 4)):
      if (t_a and adj_a) or (t_b and adj_b):
        continue
      self._testSparseSparse(t_a, t_b, adj_a, adj_b)

  def _testSparseDense(self, transpose_a, transpose_b, adjoint_a, adjoint_b):
    if not self._gpu_available:
      return

    sparsify = lambda m: m * (m > 0)
    dense_shape_a = [5, 13, 7] if transpose_a or adjoint_a else [5, 7, 13]
    dense_shape_b = [5, 15, 13] if transpose_b or adjoint_b else [5, 13, 15]
    dtypes_to_test = [np.float32, np.complex64, np.complex128]
    for dtype in dtypes_to_test:
      a_mats = sparsify((np.random.randn(*dense_shape_a) +
                         1.j * np.random.randn(*dense_shape_a))).astype(dtype)
      b_mats = (np.random.randn(*dense_shape_b) +
                1.j * np.random.randn(*dense_shape_b)).astype(dtype)
      a_sm = sparse_csr_matrix_ops.CSRSparseMatrix(a_mats)
      c_dense = test_util.matmul_without_tf32(
          a_mats,
          b_mats,
          transpose_a=transpose_a,
          transpose_b=transpose_b,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b)
      c_sm_dense = sparse_csr_matrix_ops.matmul(
          a_sm,
          b_mats,
          transpose_a=transpose_a,
          transpose_b=transpose_b,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b)
      c_dense, c_sm_dense = self.evaluate([c_dense, c_sm_dense])
      self.assertAllClose(c_dense, c_sm_dense)

  @test_util.run_in_graph_and_eager_modes
  def testSparseDense(self):
    for (t_a, t_b, adj_a, adj_b) in itertools.product(*(([False, True],) * 4)):
      if (t_a and adj_a) or (t_b and adj_b):
        continue
      self._testSparseDense(t_a, t_b, adj_a, adj_b)

  def _testDenseSparse(self, transpose_a, transpose_b, adjoint_a, adjoint_b):
    if not self._gpu_available:
      return

    sparsify = lambda m: m * (m > 0)
    dense_shape_a = [5, 13, 7] if transpose_a or adjoint_a else [5, 7, 13]
    dense_shape_b = [5, 15, 13] if transpose_b or adjoint_b else [5, 13, 15]
    dtypes_to_test = [np.float32, np.complex64, np.complex128]
    for dtype in dtypes_to_test:
      a_mats = (np.random.randn(*dense_shape_a) +
                1.j * np.random.randn(*dense_shape_a)).astype(dtype)
      b_mats = sparsify((np.random.randn(*dense_shape_b) +
                         1.j * np.random.randn(*dense_shape_b))).astype(dtype)
      b_sm = sparse_csr_matrix_ops.CSRSparseMatrix(b_mats)
      c_dense = test_util.matmul_without_tf32(
          a_mats,
          b_mats,
          transpose_a=transpose_a,
          transpose_b=transpose_b,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b)
      c_sm_dense = sparse_csr_matrix_ops.matmul(
          a_mats,
          b_sm,
          transpose_a=transpose_a,
          transpose_b=transpose_b,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b)
      c_dense, c_sm_dense = self.evaluate([c_dense, c_sm_dense])
      self.assertAllClose(c_dense, c_sm_dense)

  @test_util.run_in_graph_and_eager_modes
  def testDenseSparse(self):
    for (t_a, t_b, adj_a, adj_b) in itertools.product(*(([False, True],) * 4)):
      if (t_a and adj_a) or (t_b and adj_b):
        continue
      self._testDenseSparse(t_a, t_b, adj_a, adj_b)


if __name__ == "__main__":
  test.main()
