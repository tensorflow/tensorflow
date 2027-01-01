# Copyright 2016 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for the gradient of `tf.sparse.sparse_dense_matmul()`."""

import numpy as np

from tensorflow.python.eager import backprop
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import sparse_tensor
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import gradient_checker
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import sparse_ops
import tensorflow.python.ops.sparse_grad  # pylint: disable=unused-import
from tensorflow.python.platform import test


class SparseTensorDenseMatMulGradientTest(test.TestCase):

  def _sparsify(self, x, indices_dtype=np.int64):
    x[x < 0.5] = 0

    non_zero = np.where(x)
    x_indices = np.vstack(non_zero).astype(indices_dtype).T
    x_values = x[non_zero]
    x_shape = x.shape

    return sparse_tensor.SparseTensor(
        indices=x_indices, values=x_values, dense_shape=x_shape), len(x_values)

  def _randomTensor(self,
                    size,
                    values_dtype,
                    adjoint=False,
                    sparse=False,
                    indices_dtype=np.int64):
    n, m = size
    x = np.random.randn(n, m).astype(values_dtype)
    if values_dtype in (np.complex64, np.complex128):
      x.imag = np.random.randn(n, m)

    if adjoint:
      x = x.transpose().conj()

    if sparse:
      return self._sparsify(x, indices_dtype=indices_dtype)
    else:
      return constant_op.constant(x, dtype=values_dtype)

  def _testGradients(self, adjoint_a, adjoint_b, name, values_dtype,
                     indices_dtype):
    n, k, m = np.random.randint(1, 10, size=3)
    sp_t, nnz = self._randomTensor(
        [n, k],
        values_dtype,
        adjoint=adjoint_a,
        sparse=True,
        indices_dtype=indices_dtype)
    dense_t = self._randomTensor([k, m], values_dtype, adjoint=adjoint_b)

    matmul = sparse_ops.sparse_tensor_dense_matmul(
        sp_t, dense_t, adjoint_a=adjoint_a, adjoint_b=adjoint_b, name=name)

    with self.cached_session():
      dense_t_shape = [m, k] if adjoint_b else [k, m]
      sp_t_val_shape = [nnz]
      delta = 1 / 16. if values_dtype == np.float16 else 1e-3
      tolerance = delta / 2. if values_dtype == np.float16 else 1e-3
      err = gradient_checker.compute_gradient_error(
          [dense_t, sp_t.values], [dense_t_shape, sp_t_val_shape],
          matmul, [n, m],
          delta=delta)
      print("%s gradient err = %s" % (name, err))
      self.assertLess(err, tolerance)

  def _testGradientsType(self, values_dtype, indices_dtype):
    for adjoint_a in [True, False]:
      for adjoint_b in [True, False]:
        name = "sparse_tensor_dense_matmul_%s_%s_%s_%s" % (
            adjoint_a, adjoint_b, values_dtype.__name__, indices_dtype.__name__)
        self._testGradients(adjoint_a, adjoint_b, name, values_dtype,
                            indices_dtype)

  @test_util.run_deprecated_v1
  def testGradients(self):
    np.random.seed(5)  # Fix seed to avoid flakiness
    self._testGradientsType(np.float16, np.int64)
    self._testGradientsType(np.float32, np.int64)
    self._testGradientsType(np.float64, np.int64)
    self._testGradientsType(np.complex64, np.int64)
    self._testGradientsType(np.complex128, np.int64)
    self._testGradientsType(np.float32, np.int32)
    self._testGradientsType(np.complex64, np.int32)

  def _testDenseTimesSparseGradients(
      self, adjoint_a, adjoint_b, name, values_dtype, indices_dtype
  ):
    n, k, m = np.random.randint(1, 10, size=3)
    dense_t = self._randomTensor([n, k], values_dtype, adjoint=adjoint_a)
    sp_t, nnz = self._randomTensor(
        [k, m],
        values_dtype,
        adjoint=adjoint_b,
        sparse=True,
        indices_dtype=indices_dtype,
    )

    matmul = sparse_ops.sparse_tensor_dense_matmul(
        dense_t, sp_t, adjoint_a=adjoint_a, adjoint_b=adjoint_b, name=name
    )

    with self.cached_session():
      dense_t_shape = [k, n] if adjoint_a else [n, k]
      sp_t_val_shape = [nnz]
      delta = 1 / 16.0 if values_dtype == np.float16 else 1e-3
      tolerance = delta / 2.0 if values_dtype == np.float16 else 1e-3
      err = gradient_checker.compute_gradient_error(
          [dense_t, sp_t.values],
          [dense_t_shape, sp_t_val_shape],
          matmul,
          [n, m],
          delta=delta,
      )
      self.assertLess(err, tolerance)

  @test_util.run_deprecated_v1
  def testDenseTimesSparseGradients(self):
    np.random.seed(5)  # Fix seed to avoid flakiness
    for values_dtype in (
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
    ):
      for adjoint_a in (True, False):
        for adjoint_b in (True, False):
          name = "dense_sparse_matmul_%s_%s_%s" % (
              adjoint_a,
              adjoint_b,
              values_dtype.__name__,
          )
          self._testDenseTimesSparseGradients(
              adjoint_a, adjoint_b, name, values_dtype, np.int64
          )

  @test_util.run_in_graph_and_eager_modes
  def testDenseTimesSparseComplexGradientParity(self):
    for dtype in (dtypes.complex64, dtypes.complex128):
      a_dense = math_ops.complex(
          constant_op.constant(
              [[1.0, 3.0], [0.0, 5.0]], dtype=dtype.real_dtype
          ),
          constant_op.constant(
              [[2.0, -1.0], [4.0, 2.0]], dtype=dtype.real_dtype
          ),
      )
      b_dense = math_ops.complex(
          constant_op.constant(
              [[2.0, 0.0], [1.0, 4.0]], dtype=dtype.real_dtype
          ),
          constant_op.constant(
              [[-1.0, 0.0], [3.0, 1.0]], dtype=dtype.real_dtype
          ),
      )
      b_indices = constant_op.constant([[0, 0], [1, 0], [1, 1]], dtypes.int64)
      b_values = array_ops.gather_nd(b_dense, b_indices)
      b_sparse = sparse_tensor.SparseTensor(
          indices=b_indices, values=b_values, dense_shape=[2, 2]
      )
      weights = math_ops.complex(
          constant_op.constant(
              [[1.0, 2.0], [0.5, -1.0]], dtype=dtype.real_dtype
          ),
          constant_op.constant(
              [[1.0, -1.0], [3.0, 2.0]], dtype=dtype.real_dtype
          ),
      )
      for adjoint_a in (False, True):
        for adjoint_b in (False, True):
          with backprop.GradientTape(persistent=True) as tape:
            tape.watch([a_dense, b_dense, b_values])
            ref_out = math_ops.matmul(
                a_dense, b_dense, adjoint_a=adjoint_a, adjoint_b=adjoint_b
            )
            sp_out = sparse_ops.sparse_tensor_dense_matmul(
                a_dense, b_sparse, adjoint_a=adjoint_a, adjoint_b=adjoint_b
            )
            ref_loss = math_ops.reduce_sum(math_ops.real(weights * ref_out))
            sp_loss = math_ops.reduce_sum(math_ops.real(weights * sp_out))

          ref_grad_a = tape.gradient(ref_loss, a_dense)
          sp_grad_a = tape.gradient(sp_loss, a_dense)
          ref_grad_b = array_ops.gather_nd(
              tape.gradient(ref_loss, b_dense), b_indices
          )
          sp_grad_b = tape.gradient(sp_loss, b_values)
          self.assertAllClose(ref_grad_a, sp_grad_a, rtol=1e-5, atol=1e-5)
          self.assertAllClose(ref_grad_b, sp_grad_b, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
  test.main()
