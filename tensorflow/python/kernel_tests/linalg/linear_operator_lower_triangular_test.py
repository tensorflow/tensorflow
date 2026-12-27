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

from absl.testing import parameterized
from tensorflow.python.framework import config
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import variables as variables_module
from tensorflow.python.ops.linalg import linalg as linalg_lib
from tensorflow.python.ops.linalg import linear_operator_test_util
from tensorflow.python.platform import test

linalg = linalg_lib


@test_util.run_all_in_graph_and_eager_modes
class LinearOperatorLowerTriangularTest(
    linear_operator_test_util.SquareLinearOperatorDerivedClassTest):
  """Most tests done in the base class LinearOperatorDerivedClassTest."""

  @staticmethod
  def skip_these_tests():
    # Cholesky does not make sense for triangular matrices.
    return ["cholesky"]

  def operator_and_matrix(self, build_info, dtype, use_placeholder,
                          ensure_self_adjoint_and_pd=False):
    shape = list(build_info.shape)
    # Upper triangle will be nonzero, but ignored.
    # Use a diagonal that ensures this matrix is well conditioned.
    tril = linear_operator_test_util.random_tril_matrix(
        shape, dtype=dtype, force_well_conditioned=True, remove_upper=False)
    if ensure_self_adjoint_and_pd:
      # Get the diagonal and make the matrix out of it.
      tril = array_ops.matrix_diag_part(tril)
      tril = math_ops.abs(tril) + 1e-1
      tril = array_ops.matrix_diag(tril)

    lin_op_tril = tril

    if use_placeholder:
      lin_op_tril = array_ops.placeholder_with_default(lin_op_tril, shape=None)

    operator = linalg.LinearOperatorLowerTriangular(
        lin_op_tril,
        is_self_adjoint=True if ensure_self_adjoint_and_pd else None,
        is_positive_definite=True if ensure_self_adjoint_and_pd else None)

    matrix = array_ops.matrix_band_part(tril, -1, 0)

    return operator, matrix

  def test_assert_non_singular(self):
    # Singular matrix with one positive eigenvalue and one zero eigenvalue.
    with self.cached_session():
      tril = [[1., 0.], [1., 0.]]
      operator = linalg.LinearOperatorLowerTriangular(tril)
      with self.assertRaisesOpError("Singular operator"):
        operator.assert_non_singular().run()

  def test_is_x_flags(self):
    # Matrix with two positive eigenvalues.
    tril = [[1., 0.], [1., 1.]]
    operator = linalg.LinearOperatorLowerTriangular(
        tril,
        is_positive_definite=True,
        is_non_singular=True,
        is_self_adjoint=False)
    self.assertTrue(operator.is_positive_definite)
    self.assertTrue(operator.is_non_singular)
    self.assertFalse(operator.is_self_adjoint)

  def test_tril_must_have_at_least_two_dims_or_raises(self):
    with self.assertRaisesRegex(ValueError, "at least 2 dimensions"):
      linalg.LinearOperatorLowerTriangular([1.])

  def test_non_square_tril_raises(self):
    for shape in ([2, 3], [4, 3, 2]):
      with self.assertRaisesRegex(ValueError, "must be square"):
        linalg_lib.LinearOperatorLowerTriangular(array_ops.ones(shape))

  def test_tril_with_unknown_dims_is_accepted(self):
    with ops.Graph().as_default():
      for shape in ([None, 3], [3, None], None):
        tril = array_ops.placeholder(dtypes.float32, shape=shape)
        linalg_lib.LinearOperatorLowerTriangular(tril)

  def test_tape_safe(self):
    tril = variables_module.Variable([[1., 0.], [0., 1.]])
    operator = linalg_lib.LinearOperatorLowerTriangular(
        tril, is_non_singular=True)
    self.check_tape_safe(operator)

  def test_convert_variables_to_tensors(self):
    tril = variables_module.Variable([[1., 0.], [0., 1.]])
    operator = linalg_lib.LinearOperatorLowerTriangular(
        tril, is_non_singular=True)
    with self.cached_session() as sess:
      sess.run([tril.initializer])
      self.check_convert_variables_to_tensors(operator)

  def test_llt_composition_with_pd_l(self):
    l = linalg_lib.LinearOperatorLowerTriangular(
        [[1., 0.], [0.5, 0.2]], is_non_singular=True, is_positive_definite=True)
    self.assertIs(l, (l @ l.H).cholesky())

  def test_llt_composition_with_non_pd_l(self):
    # The tril matrix here is selected so that multiplying the rows by the sign
    # (the correct thing to do) is different than multiplying the columns.
    l = linalg_lib.LinearOperatorLowerTriangular(
        [[-1., 0., 0.], [0.5, 0.2, 0.], [0.1, 0.1, 1.]], is_non_singular=True)
    llt = l @ l.H
    chol = llt.cholesky()
    self.assertIsInstance(chol, linalg_lib.LinearOperatorLowerTriangular)
    self.assertGreater(self.evaluate(chol.diag_part()).min(), 0)
    self.assertAllClose(
        self.evaluate(llt.to_dense()), self.evaluate(
            (chol @ chol.H).to_dense()))

  def test_llt_composition_with_non_pd_complex_l(self):
    # The tril matrix here is selected so that multiplying the rows by the sign
    # (the correct thing to do) is different than multiplying the columns.
    i = math_ops.complex(0., 1.)
    l = linalg_lib.LinearOperatorLowerTriangular(
        [[-1. + i, 0., 0.], [0.5, 0.2 - 2 * i, 0.], [0.1, 0.1, 1.]],
        is_non_singular=True)
    llt = l @ l.H
    chol = llt.cholesky()
    self.assertIsInstance(chol, linalg_lib.LinearOperatorLowerTriangular)
    self.assertGreater(self.evaluate(math_ops.real(chol.diag_part())).min(), 0)
    self.assertAllClose(
        self.evaluate(math_ops.imag(chol.diag_part())).min(), 0)
    self.assertAllClose(
        self.evaluate(llt.to_dense()), self.evaluate(
            (chol @ chol.H).to_dense()))


@test_util.run_all_in_graph_and_eager_modes
class LinearOperatorLowerTriangularMatmulTest(
    test.TestCase, parameterized.TestCase):

  @parameterized.named_parameters(
      ("unbatched",
       [[1., 0., 0.], [2., 1., 0.], [2., 3., 3.]],
       [2., 2., 3.]),
      ("batched",
       [[[1., 0.], [2., 1.]], [[3., 0.], [4., 5.]]],
       [[2., 3.], [4., 5.]]),
  )
  def test_matmul_triangular_and_diag_returns_lower_triangular(
      self, tril_data, diag_data):
    operator1 = linalg.LinearOperatorLowerTriangular(tril_data)
    operator2 = linalg.LinearOperatorDiag(diag_data)

    operator_matmul = operator1.matmul(operator2)

    self.assertIsInstance(
        operator_matmul,
        linalg.LinearOperatorLowerTriangular)
    self.assertAllClose(
        self.evaluate(math_ops.matmul(
            operator1.to_dense(),
            operator2.to_dense())),
        self.evaluate(operator_matmul.to_dense()))

  @parameterized.named_parameters(
      ("unbatched",
       [[1., 0., 0.], [2., 1., 0.], [2., 3., 3.]],
       [2., 2., 3.]),
      ("batched",
       [[[1., 0.], [2., 1.]], [[3., 0.], [4., 5.]]],
       [[2., 3.], [4., 5.]]),
  )
  def test_matmul_diag_and_triangular_returns_lower_triangular(
      self, tril_data, diag_data):
    operator1 = linalg.LinearOperatorLowerTriangular(tril_data)
    operator2 = linalg.LinearOperatorDiag(diag_data)

    operator_matmul = operator2.matmul(operator1)

    self.assertIsInstance(
        operator_matmul,
        linalg.LinearOperatorLowerTriangular)
    self.assertAllClose(
        self.evaluate(math_ops.matmul(
            operator2.to_dense(),
            operator1.to_dense())),
        self.evaluate(operator_matmul.to_dense()))


if __name__ == "__main__":
  config.enable_tensor_float_32_execution(False)
  linear_operator_test_util.add_tests(LinearOperatorLowerTriangularTest)
  test.main()
