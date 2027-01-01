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
"""Tests for Python ops defined in math_grad.py."""

import math

from absl.testing import parameterized
import numpy as np

from tensorflow.python.eager import backprop
from tensorflow.python.eager import context
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.framework import tensor_shape
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import gradient_checker
from tensorflow.python.ops import gradient_checker_v2
from tensorflow.python.ops import gradients
from tensorflow.python.ops import linalg_ops
from tensorflow.python.ops import math_grad
from tensorflow.python.ops import math_ops
from tensorflow.python.platform import test


class InferGradientReductionAxes(test.TestCase, parameterized.TestCase):

  @parameterized.parameters(
      (None, None, None, None),
      (None, [], None, None),
      ([], [], [], []),
      ([], [None], [0], []),
      ([None], [None], None, None),
      ([None, 1], [None], [1], [0]),
      ([None, 1], [1, None], [1], [0]),
      ([None, 1], [2, None], None, None),
      ([2], [1], [], [0]),
      ([2], [2], [], []),
      ([3, 1, 5, 1, 7], [2, 1, 4, 7], [1, 3], [0, 2]),
  )
  def testShapes(self, x_shape, y_shape, expected_x_axes, expected_y_axes):
    x_axes1, y_axes1 = math_grad._InferGradientReductionAxes(
        tensor_shape.TensorShape(x_shape), tensor_shape.TensorShape(y_shape))
    y_axes2, x_axes2 = math_grad._InferGradientReductionAxes(
        tensor_shape.TensorShape(y_shape), tensor_shape.TensorShape(x_shape))
    self.assertEqual(x_axes1, x_axes2)
    self.assertEqual(y_axes1, y_axes2)
    self.assertEqual(expected_x_axes, x_axes1)
    self.assertEqual(expected_y_axes, y_axes1)


class SquaredDifferenceOpTest(test.TestCase):

  def _testGrad(self, left_shape, right_shape):

    if len(left_shape) > len(right_shape):
      output_shape = left_shape
    else:
      output_shape = right_shape
    l = np.random.randn(*left_shape)
    r = np.random.randn(*right_shape)

    with self.cached_session():
      left_tensor = constant_op.constant(l, shape=left_shape)
      right_tensor = constant_op.constant(r, shape=right_shape)
      output = math_ops.squared_difference(left_tensor, right_tensor)
      left_err = gradient_checker.compute_gradient_error(
          left_tensor, left_shape, output, output_shape, x_init_value=l)
      right_err = gradient_checker.compute_gradient_error(
          right_tensor, right_shape, output, output_shape, x_init_value=r)
    self.assertLess(left_err, 1e-10)
    self.assertLess(right_err, 1e-10)

  @test_util.run_deprecated_v1
  def testGrad(self):
    self._testGrad([1, 2, 3, 2], [3, 2])
    self._testGrad([2, 4], [3, 2, 4])


class AbsOpTest(test.TestCase):

  def _biasedRandN(self, shape, bias=0.1, sigma=1.0):
    """Returns samples from a normal distribution shifted `bias` away from 0."""
    value = np.random.randn(*shape) * sigma
    return value + np.sign(value) * bias

  def _testGrad(self, shape, dtype=None, max_error=None, bias=None, sigma=None):
    np.random.seed(7)
    if dtype in (dtypes.complex64, dtypes.complex128):
      value = math_ops.complex(
          self._biasedRandN(
              shape, bias=bias, sigma=sigma),
          self._biasedRandN(
              shape, bias=bias, sigma=sigma))
    else:
      value = ops.convert_to_tensor(
          self._biasedRandN(
              shape, bias=bias), dtype=dtype)

    with self.cached_session():
      output = math_ops.abs(value)
      error = gradient_checker.compute_gradient_error(
          value, shape, output, output.get_shape().as_list())
    self.assertLess(error, max_error)

  @test_util.run_deprecated_v1
  def testComplexAbs(self):
    # Bias random test values away from zero to avoid numeric instabilities.
    self._testGrad(
        [3, 3], dtype=dtypes.float32, max_error=2e-5, bias=0.1, sigma=1.0)
    self._testGrad(
        [3, 3], dtype=dtypes.complex64, max_error=2e-5, bias=0.1, sigma=1.0)

    # Ensure stability near the pole at zero.
    self._testGrad(
        [3, 3], dtype=dtypes.float32, max_error=100.0, bias=0.0, sigma=0.1)
    self._testGrad(
        [3, 3], dtype=dtypes.complex64, max_error=100.0, bias=0.0, sigma=0.1)


class MinOrMaxGradientTest(test.TestCase):

  @test_util.run_deprecated_v1
  def testMinGradient(self):
    inputs = constant_op.constant([1.0], dtype=dtypes.float32)
    outputs = math_ops.reduce_min(array_ops.concat([inputs, inputs], 0))
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(inputs, [1], outputs, [])
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testMaxGradient(self):
    inputs = constant_op.constant([1.0], dtype=dtypes.float32)
    outputs = math_ops.reduce_max(array_ops.concat([inputs, inputs], 0))
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(inputs, [1], outputs, [])
      self.assertLess(error, 1e-4)


class MaximumOrMinimumGradientTest(test.TestCase):

  @test_util.run_deprecated_v1
  def testMaximumGradient(self):
    inputs = constant_op.constant([1.0, 2.0, 3.0, 4.0], dtype=dtypes.float32)
    outputs = math_ops.maximum(inputs, 3.0)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(inputs, [4], outputs, [4])
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testMinimumGradient(self):
    inputs = constant_op.constant([1.0, 2.0, 3.0, 4.0], dtype=dtypes.float32)
    outputs = math_ops.minimum(inputs, 2.0)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(inputs, [4], outputs, [4])
      self.assertLess(error, 1e-4)


class ProdGradientTest(test.TestCase):

  @test_util.run_deprecated_v1
  def testProdGradient(self):
    inputs = constant_op.constant([[1., 2.], [3., 4.]],
                                  dtype=dtypes.float32)
    outputs = math_ops.reduce_prod(inputs)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(
          inputs, inputs.get_shape().as_list(),
          outputs, outputs.get_shape().as_list())
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testProdGradientForNegativeAxis(self):
    inputs = constant_op.constant([[1., 2.], [3., 4.]],
                                  dtype=dtypes.float32)
    outputs = math_ops.reduce_prod(inputs, -1)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(
          inputs, inputs.get_shape().as_list(),
          outputs, outputs.get_shape().as_list())
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testProdGradientComplex(self):
    for dtype in dtypes.complex64, dtypes.complex128:
      inputs = constant_op.constant([[1 + 3j, 2 - 1j], [3j, 4]],
                                    dtype=dtype)
      outputs = math_ops.reduce_prod(inputs)
      with self.cached_session():
        error = gradient_checker.compute_gradient_error(
            inputs, inputs.get_shape().as_list(),
            outputs, outputs.get_shape().as_list())
        self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testProdGradientForNegativeAxisComplex(self):
    for dtype in dtypes.complex64, dtypes.complex128:
      inputs = constant_op.constant([[1 + 3j, 2 - 1j], [3j, 4]],
                                    dtype=dtype)
      outputs = math_ops.reduce_prod(inputs, -1)
      with self.cached_session():
        error = gradient_checker.compute_gradient_error(
            inputs, inputs.get_shape().as_list(),
            outputs, outputs.get_shape().as_list())
        self.assertLess(error, 1e-4)


@test_util.run_all_in_graph_and_eager_modes
class EuclideanNormGradientTest(test.TestCase):

  def testBasic(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([3], dtype=dtype)
      grad = gradient_checker_v2.compute_gradient(
          math_ops.reduce_euclidean_norm, [x])
      err = gradient_checker_v2.max_error(*grad)
      self.assertLess(err, 1e-3)

  def testNegative(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([-3], dtype=dtype)
      grad = gradient_checker_v2.compute_gradient(
          math_ops.reduce_euclidean_norm, [x])
      err = gradient_checker_v2.max_error(*grad)
      self.assertLess(err, 1e-3)

  def testKeepdims(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([3], dtype=dtype)
      grad = gradient_checker_v2.compute_gradient(
          math_ops.reduce_euclidean_norm, [x])
      err = gradient_checker_v2.max_error(*grad)
      self.assertLess(err, 1e-3)

  def testGradientChain(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([3], dtype=dtype)
      grad = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.reduce_euclidean_norm(x) * 5, [x])
      err = gradient_checker_v2.max_error(*grad)
      self.assertLess(err, 1e-3)

  def testTwoElements(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([3, -4], dtype=dtype)
      grad = gradient_checker_v2.compute_gradient(
          math_ops.reduce_euclidean_norm, [x])
      err = gradient_checker_v2.max_error(*grad)
      self.assertLess(err, 1e-3)

  def testNegativeZero(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([1.0, -0.0], dtype=dtype)

      with backprop.GradientTape() as tape:
        tape.watch(x)
        y = math_ops.reduce_euclidean_norm(x)

      dx = tape.gradient(y, x)
      dx_answer = constant_op.constant([1.0, -0.0], dtype=dtype)
      self.assertAllClose(dx, dx_answer)
      self.assertAllClose(1.0 / dx, 1.0 / dx_answer)

  def testZeros(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([0.0, -0.0], dtype=dtype)

      with backprop.GradientTape() as tape:
        tape.watch(x)
        y = math_ops.reduce_euclidean_norm(x)

      dx = tape.gradient(y, x)
      dx_answer = constant_op.constant([0.0, 0.0], dtype=dtype)
      self.assertAllClose(dx, dx_answer)

  def test2D_1(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[-3, 5], [7, 11]], dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          math_ops.reduce_euclidean_norm, [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 1e-3)

  def test2D_2(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[-3, 5], [7, 11]], dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.reduce_euclidean_norm(x, 0), [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 1e-3)

  def test2D_3(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[-3, 5], [7, 11]], dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.reduce_euclidean_norm(x, 1), [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 1e-3)

  def test2D_4(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[3], [4]], dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.reduce_euclidean_norm(x, 1), [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 1e-3)

  def test3D_1(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[[-3, 5], [7, 11]], [[13, 17], [19, 23]]],
                               dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          math_ops.reduce_euclidean_norm, [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 2e-3)

  def test3D_2(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[[-3, 5], [7, 11]], [[13, 17], [19, 23]]],
                               dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.reduce_euclidean_norm(x, 0), [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 2e-3)

  def test3D_3(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[[-3, 5], [7, 11]], [[13, 17], [19, 23]]],
                               dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.reduce_euclidean_norm(x, 1), [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 3e-3)

  def test3D_4(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x = constant_op.constant([[[-3, 5], [7, 11]], [[13, 17], [19, 23]]],
                               dtype=dtype)
      grads = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.reduce_euclidean_norm(x, 2), [x])
      err = gradient_checker_v2.max_error(*grads)
      self.assertLess(err, 2e-3)


@test_util.run_all_in_graph_and_eager_modes
class LinalgNormGradientTest(test.TestCase):

  def testZeroGrad(self):
    for dtype in [
        dtypes.float32,
        dtypes.float64,
        dtypes.complex64,
        dtypes.complex128,
    ]:
      x = constant_op.constant([0.0, 0.0], dtype=dtype)

      with backprop.GradientTape() as tape:
        tape.watch(x)
        y = linalg_ops.norm_v2(x)

      dx = tape.gradient(y, x)
      self.assertAllClose(dx, [0.0, 0.0])

  def testNonZeroGrad(self):
    for dtype in [
        dtypes.float32,
        dtypes.float64,
        dtypes.complex64,
        dtypes.complex128,
    ]:
      x = constant_op.constant([3.0, 4.0], dtype=dtype)

      with backprop.GradientTape() as tape:
        tape.watch(x)
        y = linalg_ops.norm_v2(x)

      dx = tape.gradient(y, x)
      # Expected: x / norm(x) = [3/5, 4/5]
      self.assertAllClose(dx, [0.6, 0.8])


class SegmentMinOrMaxGradientTest(test.TestCase):

  @test_util.run_deprecated_v1
  def testSegmentMinGradient(self):
    data = constant_op.constant([1.0, 2.0, 3.0], dtype=dtypes.float32)
    segment_ids = constant_op.constant([0, 0, 1], dtype=dtypes.int64)
    segment_min = math_ops.segment_min(data, segment_ids)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(data, [3], segment_min,
                                                      [2])
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testSegmentMaxGradient(self):
    data = constant_op.constant([1.0, 2.0, 3.0], dtype=dtypes.float32)
    segment_ids = constant_op.constant([0, 0, 1], dtype=dtypes.int64)
    segment_max = math_ops.segment_max(data, segment_ids)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(data, [3], segment_max,
                                                      [2])
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testSegmentMinGradientWithTies(self):
    inputs = constant_op.constant([1.0], dtype=dtypes.float32)
    data = array_ops.concat([inputs, inputs], 0)
    segment_ids = constant_op.constant([0, 0], dtype=dtypes.int64)
    segment_min = math_ops.segment_min(data, segment_ids)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(inputs, [1], segment_min,
                                                      [1])
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testSegmentMaxGradientWithTies(self):
    inputs = constant_op.constant([1.0], dtype=dtypes.float32)
    data = array_ops.concat([inputs, inputs], 0)
    segment_ids = constant_op.constant([0, 0], dtype=dtypes.int64)
    segment_max = math_ops.segment_max(data, segment_ids)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(inputs, [1], segment_max,
                                                      [1])
      self.assertLess(error, 1e-4)


@test_util.run_all_in_graph_and_eager_modes
class SegmentProdGradientTest(test.TestCase, parameterized.TestCase):

  def _run_gradient_check(self, data, segment_ids, tol=2e-4):

    def _segment_prod(x):
      return math_ops.segment_prod(x, segment_ids)

    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(_segment_prod, [data]))
    self.assertLess(err, tol)

  def testSegmentProdGradientWithoutOverlap(self):
    data = constant_op.constant([[1, 2, 3, 4], [4, 3, 2, 1], [5, 6, 7, 8]],
                                dtype=dtypes.float32)
    segment_ids = constant_op.constant([0, 1, 2], dtype=dtypes.int64)
    self._run_gradient_check(data, segment_ids)

  def testSegmentProdGradientWithoutZeros(self):
    data = constant_op.constant([[1, 2, 3, 4], [4, 3, 2, 1], [5, 6, 7, 8]],
                                dtype=dtypes.float32)
    segment_ids = constant_op.constant([0, 0, 1], dtype=dtypes.int64)
    self._run_gradient_check(data, segment_ids)

  def testSegmentProdGradientWithZeros(self):
    data = constant_op.constant([[0, 2, 3, 4], [0, 0, 2, 0], [5, 0, 7, 0]],
                                dtype=dtypes.float32)
    segment_ids = constant_op.constant([0, 0, 1], dtype=dtypes.int64)
    self._run_gradient_check(data, segment_ids)

  def testSegmentProdGradientWithEmptySegment(self):
    data = constant_op.constant([[1, 2, 3, 4], [4, 3, 2, 1], [5, 6, 7, 8]],
                                dtype=dtypes.float32)
    segment_ids = constant_op.constant([0, 0, 2], dtype=dtypes.int64)
    self._run_gradient_check(data, segment_ids)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  def testSegmentProdGradientComplex(self, dtype):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    data = constant_op.constant(
        [
            [1.0 + 2.0j, 0.0 + 0.0j, 2.0 - 1.0j, 0.0 + 0.0j],
            [0.5 - 1.5j, 1.5 + 0.5j, 0.0 + 0.0j, 0.0 + 0.0j],
            [0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 1.0j, 0.5 + 1.5j],
            [2.0 + 0.5j, -1.0 + 2.0j, 0.5 - 0.5j, 1.0 - 1.0j],
        ],
        dtype=dtype,
    )
    segment_ids = constant_op.constant([0, 0, 1, 3], dtype=dtypes.int64)
    self._run_gradient_check(data, segment_ids, tol=tol)


@test_util.run_all_in_graph_and_eager_modes
class UnsortedSegmentProdGradientTest(test.TestCase, parameterized.TestCase):

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  def testUnsortedSegmentProdGradientComplex(self, dtype):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    data = constant_op.constant(
        [
            [1.0 + 2.0j, 0.0 + 0.0j, 0.0 + 0.0j, 1.5 - 0.5j],
            [0.5 - 1.5j, 2.0 + 1.0j, 0.0 + 0.0j, 0.0 + 0.0j],
            [-1.0 + 0.5j, 1.5 - 0.5j, 2.0 - 1.0j, 0.5 + 1.0j],
            [0.25 + 1.25j, 0.0 + 0.0j, 1.0 + 0.5j, 0.0 + 0.0j],
        ],
        dtype=dtype,
    )
    segment_ids = constant_op.constant([2, 0, -1, 0], dtype=dtypes.int64)
    num_segments = 4

    def _unsorted_segment_prod(x):
      return math_ops.unsorted_segment_prod(x, segment_ids, num_segments)

    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(_unsorted_segment_prod, [data])
    )
    self.assertLess(err, tol)


class FloorModGradientTest(test.TestCase):

  @test_util.run_deprecated_v1
  def testFloorModGradient(self):
    # Making sure the input is not near the discontinuity point where
    # x/y == floor(x/y)
    ns = constant_op.constant([17.], dtype=dtypes.float32)
    inputs = constant_op.constant([131.], dtype=dtypes.float32)
    floor_mod = math_ops.floormod(inputs, ns)
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(inputs, [1],
                                                      floor_mod, [1])
      self.assertLess(error, 1e-4)


class DivNoNanGradientTest(test.TestCase):

  @test_util.run_deprecated_v1
  def testBasicGradient(self):
    inputs = constant_op.constant(np.arange(-3, 3),
                                  dtype=dtypes.float32)
    outputs = math_ops.div_no_nan(inputs, 1 + math_ops.abs(inputs))
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(
          inputs,
          inputs.get_shape().as_list(), outputs,
          outputs.get_shape().as_list())
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testGradientWithDenominatorIsZero(self):
    x = constant_op.constant(np.arange(-3, 3),
                             dtype=dtypes.float32)
    y = array_ops.zeros_like(x,
                             dtype=dtypes.float32)
    outputs = math_ops.div_no_nan(x, y)
    with self.cached_session():
      dx, dy = gradients.gradients(outputs, [x, y])
      self.assertAllClose(dx, np.zeros(x.shape.as_list()))
      self.assertAllClose(dy, np.zeros(y.shape.as_list()))


class MulNoNanGradientTest(test.TestCase, parameterized.TestCase):

  @test_util.run_deprecated_v1
  def testBasicGradient(self):
    inputs = constant_op.constant(np.arange(-3, 3), dtype=dtypes.float32)
    outputs = math_ops.mul_no_nan(inputs, 1 + math_ops.abs(inputs))
    with self.cached_session():
      error = gradient_checker.compute_gradient_error(
          inputs,
          inputs.get_shape().as_list(), outputs,
          outputs.get_shape().as_list())
      self.assertLess(error, 1e-4)

  @test_util.run_deprecated_v1
  def testGradientWithRhsIsZero(self):
    x_vals = [0, 1.0, np.nan, np.inf, -np.inf]
    x = constant_op.constant(x_vals, dtype=dtypes.float32)
    y = array_ops.zeros_like(x, dtype=dtypes.float32)
    outputs = math_ops.mul_no_nan(x, y)
    with self.cached_session():
      dx, dy = gradients.gradients(outputs, [x, y])
      self.assertAllClose(dx, np.zeros(x.shape.as_list()))
      self.assertAllClose(dy, x_vals)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexGradientEqualShapes(self, dtype):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    x = constant_op.constant([1.5 + 2.0j, -0.5 + 1.0j], dtype=dtype)
    y = constant_op.constant([0.5 - 1.5j, 2.0 + 0.5j], dtype=dtype)
    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(math_ops.mul_no_nan, [x, y])
    )
    self.assertLess(err, tol)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexGradientBroadcast(self, dtype):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    x = constant_op.constant(
        [[1.0 + 2.0j, -0.5 + 1.5j], [2.0 - 1.0j, 0.5 + 0.5j]], dtype=dtype
    )
    y = constant_op.constant([[0.5 - 1.0j, -1.5 + 0.5j]], dtype=dtype)
    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(math_ops.mul_no_nan, [x, y])
    )
    self.assertLess(err, tol)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexGradientWithRhsIsZero(self, dtype):
    x_vals = [0.0 + 0.0j, 1.0 + 2.0j, complex(np.nan, 1.0)]
    x = constant_op.constant(x_vals, dtype=dtype)
    y = array_ops.zeros_like(x, dtype=dtype)
    with backprop.GradientTape() as tape:
      tape.watch([x, y])
      out = math_ops.mul_no_nan(x, y)
    dx, dy = self.evaluate(tape.gradient(out, [x, y]))
    self.assertAllClose(
        dx, np.zeros(x.shape.as_list(), dtype=dtype.as_numpy_dtype)
    )
    self.assertAllClose(
        dy, np.conj(np.array(x_vals, dtype=dtype.as_numpy_dtype))
    )


class XlogyTest(test.TestCase, parameterized.TestCase):

  def _xlogy_gradients(self, x, y):
    xlogy_xgrad = self.evaluate(gradients.gradients(math_ops.xlogy(x, y), x)[0])
    xlogy_ygrad = self.evaluate(gradients.gradients(math_ops.xlogy(x, y), y)[0])
    return xlogy_xgrad, xlogy_ygrad

  @test_util.run_deprecated_v1
  def testNonZeroValuesGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0.1, dtype=dtype)
      y = constant_op.constant(3.1, dtype=dtype)
      xlogy_xgrad, xlogy_ygrad = self._xlogy_gradients(x, y)
      xlogy_expected_xgrad = self.evaluate(math_ops.log(y))
      xlogy_expected_ygrad = self.evaluate(x / y)
      self.assertAllClose(xlogy_expected_xgrad, xlogy_xgrad)
      self.assertAllClose(xlogy_expected_ygrad, xlogy_ygrad)

  @test_util.run_deprecated_v1
  def testZeroXGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      for y_val in [3.1, 0.0]:
        x = constant_op.constant(0.0, dtype=dtype)
        y = constant_op.constant(y_val, dtype=dtype)
        xlogy_xgrad, xlogy_ygrad = self._xlogy_gradients(x, y)
        # Gradient w.r.t. x at x=0 should be log(y), not 0.
        # d/dx x*log(y) = log(y) for all x including x=0.
        expected_xgrad = self.evaluate(math_ops.log(y))
        zero = self.evaluate(x)
        self.assertAllClose(expected_xgrad, xlogy_xgrad)
        self.assertAllClose(zero, xlogy_ygrad)

  @test_util.run_deprecated_v1
  def testZeroYGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0.1, dtype=dtype)
      y = constant_op.constant(0., dtype=dtype)
      xlogy_xgrad, xlogy_ygrad = self._xlogy_gradients(x, y)
      self.assertAllClose(-np.inf, xlogy_xgrad)
      self.assertAllClose(np.inf, xlogy_ygrad)

  @test_util.run_deprecated_v1
  def testZeroXYGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0., dtype=dtype)
      y = constant_op.constant(0., dtype=dtype)
      xlogy_xgrad, xlogy_ygrad = self._xlogy_gradients(x, y)
      # Gradient w.r.t. x at x=0, y=0 is log(0) = -inf.
      self.assertAllClose(-np.inf, xlogy_xgrad)
      zero = self.evaluate(x)
      self.assertAllClose(zero, xlogy_ygrad)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexGrad(self, dtype):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    x = constant_op.constant(
        [[1.5 + 0.5j, -0.5 + 1.5j], [0.25 - 0.75j, 1.0 + 1.0j]], dtype=dtype
    )
    y = constant_op.constant([[1.5 + 1.0j, 2.0 - 0.5j]], dtype=dtype)
    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(math_ops.xlogy, [x, y])
    )
    self.assertLess(err, tol)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexZeroXAndNegativeRealYGrad(self, dtype):
    x = constant_op.constant([0.0 + 0.0j, 1.0 + 0.5j], dtype=dtype)
    y = constant_op.constant([1.5 + 2.0j, -2.0 + 0.0j], dtype=dtype)
    with backprop.GradientTape() as tape:
      tape.watch([x, y])
      out = math_ops.xlogy(x, y)
    dx, dy = self.evaluate(tape.gradient(out, [x, y]))
    y_np = np.array([1.5 + 2.0j, -2.0 + 0.0j], dtype=dtype.as_numpy_dtype)
    x_np = np.array([0.0 + 0.0j, 1.0 + 0.5j], dtype=dtype.as_numpy_dtype)
    self.assertAllClose(np.conj(np.log(y_np)), dx)
    self.assertAllClose(np.conj(x_np / y_np), dy)


class Xlog1pyTest(test.TestCase, parameterized.TestCase):

  def _xlog1py_gradients(self, x, y):
    xlog1py_xgrad = self.evaluate(
        gradients.gradients(math_ops.xlog1py(x, y), x)[0])
    xlog1py_ygrad = self.evaluate(
        gradients.gradients(math_ops.xlog1py(x, y), y)[0])
    return xlog1py_xgrad, xlog1py_ygrad

  @test_util.run_deprecated_v1
  def testNonZeroValuesGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0.1, dtype=dtype)
      y = constant_op.constant(3.1, dtype=dtype)
      xlog1py_xgrad, xlog1py_ygrad = self._xlog1py_gradients(x, y)
      xlog1py_expected_xgrad = self.evaluate(math_ops.log1p(y))
      xlog1py_expected_ygrad = self.evaluate(x / (1. + y))
      self.assertAllClose(xlog1py_expected_xgrad, xlog1py_xgrad)
      self.assertAllClose(xlog1py_expected_ygrad, xlog1py_ygrad)

  @test_util.run_deprecated_v1
  def testZeroXGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      for y_val in [3.1, -1.0]:
        x = constant_op.constant(0.0, dtype=dtype)
        y = constant_op.constant(y_val, dtype=dtype)
        xlog1py_xgrad, xlog1py_ygrad = self._xlog1py_gradients(x, y)
        # Gradient w.r.t. x at x=0 should be log1p(y), not 0.
        # d/dx x*log1p(y) = log1p(y) for all x including x=0.
        expected_xgrad = self.evaluate(math_ops.log1p(y))
        zero = self.evaluate(x)
        self.assertAllClose(expected_xgrad, xlog1py_xgrad)
        self.assertAllClose(zero, xlog1py_ygrad)

  @test_util.run_deprecated_v1
  def testNegOneYGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0.1, dtype=dtype)
      y = constant_op.constant(-1., dtype=dtype)
      xlog1py_xgrad, xlog1py_ygrad = self._xlog1py_gradients(x, y)
      self.assertAllClose(-np.inf, xlog1py_xgrad)
      self.assertAllClose(np.inf, xlog1py_ygrad)

  @test_util.run_deprecated_v1
  def testZeroXNegOneYGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0., dtype=dtype)
      y = constant_op.constant(-1., dtype=dtype)
      xlog1py_xgrad, xlog1py_ygrad = self._xlog1py_gradients(x, y)
      # Gradient w.r.t. x at x=0, y=-1 is log1p(-1) = log(0) = -inf.
      self.assertAllClose(-np.inf, xlog1py_xgrad)
      zero = self.evaluate(x)
      self.assertAllClose(zero, xlog1py_ygrad)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexGrad(self, dtype):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    x = constant_op.constant(
        [[1.5 + 0.5j, -0.5 + 1.5j], [0.25 - 0.75j, 1.0 + 1.0j]], dtype=dtype
    )
    y = constant_op.constant([[0.5 + 1.0j, 1.5 - 0.5j]], dtype=dtype)
    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(math_ops.xlog1py, [x, y])
    )
    self.assertLess(err, tol)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexZeroXAndNegativeRealYGrad(self, dtype):
    x = constant_op.constant([0.0 + 0.0j, 1.0 + 0.5j], dtype=dtype)
    y = constant_op.constant([1.5 + 2.0j, -2.0 + 0.0j], dtype=dtype)
    with backprop.GradientTape() as tape:
      tape.watch([x, y])
      out = math_ops.xlog1py(x, y)
    dx, dy = self.evaluate(tape.gradient(out, [x, y]))
    y_np = np.array([1.5 + 2.0j, -2.0 + 0.0j], dtype=dtype.as_numpy_dtype)
    x_np = np.array([0.0 + 0.0j, 1.0 + 0.5j], dtype=dtype.as_numpy_dtype)
    self.assertAllClose(np.conj(np.log1p(y_np)), dx)
    self.assertAllClose(np.conj(x_np / (1.0 + y_np)), dy)


class XdivyTest(test.TestCase, parameterized.TestCase):

  def _xdivy_gradients(self, x, y):
    xdivy_xgrad = self.evaluate(gradients.gradients(math_ops.xdivy(x, y), x)[0])
    xdivy_ygrad = self.evaluate(gradients.gradients(math_ops.xdivy(x, y), y)[0])
    return xdivy_xgrad, xdivy_ygrad

  @test_util.run_deprecated_v1
  def testNonZeroValuesGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0.1, dtype=dtype)
      y = constant_op.constant(3.1, dtype=dtype)
      xdivy_xgrad, xdivy_ygrad = self._xdivy_gradients(x, y)
      xdivy_expected_xgrad = self.evaluate(1 / y)
      xdivy_expected_ygrad = self.evaluate(-x / y**2)
      self.assertAllClose(xdivy_expected_xgrad, xdivy_xgrad)
      self.assertAllClose(xdivy_expected_ygrad, xdivy_ygrad)

  @test_util.run_deprecated_v1
  def testZeroXGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      for y_val in [3.1, 0.0]:
        x = constant_op.constant(0.0, dtype=dtype)
        y = constant_op.constant(y_val, dtype=dtype)
        xdivy_xgrad, xdivy_ygrad = self._xdivy_gradients(x, y)
        # Gradient w.r.t. x at x=0 should be 1 / y, not 0.
        # d/dx (x / y) = 1 / y for all x including x=0.
        expected_xgrad = self.evaluate(1 / y)
        zero = self.evaluate(x)
        self.assertAllClose(expected_xgrad, xdivy_xgrad)
        self.assertAllClose(zero, xdivy_ygrad)

  @test_util.run_deprecated_v1
  def testZeroYGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0.1, dtype=dtype)
      y = constant_op.constant(0., dtype=dtype)
      xdivy_xgrad, xdivy_ygrad = self._xdivy_gradients(x, y)
      self.assertAllClose(np.inf, xdivy_xgrad)
      self.assertAllClose(-np.inf, xdivy_ygrad)

  @test_util.run_deprecated_v1
  def testZeroXYGrad(self):
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      x = constant_op.constant(0., dtype=dtype)
      y = constant_op.constant(0., dtype=dtype)
      xdivy_xgrad, xdivy_ygrad = self._xdivy_gradients(x, y)
      # Gradient w.r.t. x at x=0, y=0 is 1 / 0 = inf.
      self.assertAllClose(np.inf, xdivy_xgrad)
      zero = self.evaluate(x)
      self.assertAllClose(zero, xdivy_ygrad)

  def testZeroNumeratorTapeGrad(self):
    x = constant_op.constant(0.0, dtype=dtypes.float64)
    y = constant_op.constant(2.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      z = math_ops.xdivy(x, y)
    grad = tape.gradient(z, x)
    self.assertAllClose(0.5, self.evaluate(grad))

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexGrad(self, dtype):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    x = constant_op.constant(
        [[1.5 + 0.5j, -0.5 + 1.5j], [0.25 - 0.75j, 1.0 + 1.0j]], dtype=dtype
    )
    y = constant_op.constant([[1.5 + 1.0j, 2.0 - 0.5j]], dtype=dtype)
    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(math_ops.xdivy, [x, y])
    )
    self.assertLess(err, tol)

  @parameterized.parameters(dtypes.complex64, dtypes.complex128)
  @test_util.run_in_graph_and_eager_modes
  def testComplexZeroXGrad(self, dtype):
    x = constant_op.constant(0.0 + 0.0j, dtype=dtype)
    y = constant_op.constant(1.5 + 2.0j, dtype=dtype)
    with backprop.GradientTape() as tape:
      tape.watch([x, y])
      out = math_ops.xdivy(x, y)
    dx, dy = self.evaluate(tape.gradient(out, [x, y]))
    y_np = np.array(1.5 + 2.0j, dtype=dtype.as_numpy_dtype)
    self.assertAllClose(np.conj(1.0 / y_np), dx)
    self.assertAllClose(np.array(0.0 + 0.0j, dtype=dtype.as_numpy_dtype), dy)


@test_util.run_all_in_graph_and_eager_modes
class CumprodGradTest(test.TestCase, parameterized.TestCase):

  def _cumprod_grad(
      self, values, axis=0, exclusive=False, reverse=False, dtype=dtypes.float64
  ):
    x = constant_op.constant(values, dtype=dtype)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.reduce_sum(
          math_ops.cumprod(x, axis=axis, exclusive=exclusive, reverse=reverse)
      )
    return self.evaluate(tape.gradient(y, x))

  def testCumprodGradients(self):
    cases = [
        ("no_zero", [2.0, 3.0, 4.0], [16.0, 10.0, 6.0]),
        ("zero_beginning", [0.0, 2.0, 3.0], [9.0, 0.0, 0.0]),
        ("zero_middle", [1.5, 0.0, 2.0, 3.0], [1.0, 13.5, 0.0, 0.0]),
        ("zero_end", [2.0, 3.0, 0.0], [4.0, 2.0, 6.0]),
        ("multiple_zeros", [2.0, 0.0, 0.0, 3.0], [1.0, 2.0, 0.0, 0.0]),
    ]
    for dtype in (dtypes.float32, dtypes.float64):
      for name, values, expected in cases:
        with self.subTest(name=name, dtype=dtype):
          self.assertAllClose(expected, self._cumprod_grad(values, dtype=dtype))

  def testCumprodGradientAxisOne(self):
    values = [[0.0, 2.0, 3.0], [2.0, 3.0, 0.0]]
    expected = [[9.0, 0.0, 0.0], [4.0, 2.0, 6.0]]
    self.assertAllClose(expected, self._cumprod_grad(values, axis=1))

  def testExclusiveCumprodGradientWithZero(self):
    self.assertAllClose(
        [1.0, 4.5, 0.0, 0.0],
        self._cumprod_grad([1.5, 0.0, 2.0, 3.0], exclusive=True),
    )

  def testReverseCumprodGradientWithZero(self):
    self.assertAllClose(
        [0.0, 15.0, 3.0, 3.0],
        self._cumprod_grad([1.5, 0.0, 2.0, 3.0], reverse=True),
    )

  def testExclusiveReverseCumprodGradientWithZero(self):
    self.assertAllClose(
        [0.0, 6.0, 3.0, 3.0],
        self._cumprod_grad([1.5, 0.0, 2.0, 3.0], exclusive=True, reverse=True),
    )

  def testCumprodGradientZeroPlacementByMode(self):
    cases = [
        ("exclusive_beginning", [0.0, 2.0, 3.0], [3.0, 0.0, 0.0], True, False),
        ("exclusive_middle", [2.0, 0.0, 3.0], [1.0, 2.0, 0.0], True, False),
        ("exclusive_end", [2.0, 3.0, 0.0], [4.0, 2.0, 0.0], True, False),
        (
            "exclusive_multiple",
            [2.0, 0.0, 3.0, 0.0],
            [1.0, 8.0, 0.0, 0.0],
            True,
            False,
        ),
        ("reverse_beginning", [0.0, 2.0, 3.0], [6.0, 3.0, 3.0], False, True),
        ("reverse_middle", [2.0, 0.0, 3.0], [0.0, 9.0, 1.0], False, True),
        ("reverse_end", [2.0, 3.0, 0.0], [0.0, 0.0, 10.0], False, True),
        (
            "reverse_multiple",
            [2.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 4.0],
            False,
            True,
        ),
        (
            "exclusive_reverse_beginning",
            [0.0, 2.0, 3.0],
            [0.0, 3.0, 3.0],
            True,
            True,
        ),
        (
            "exclusive_reverse_middle",
            [2.0, 0.0, 3.0],
            [0.0, 3.0, 1.0],
            True,
            True,
        ),
        ("exclusive_reverse_end", [2.0, 3.0, 0.0], [0.0, 0.0, 4.0], True, True),
        (
            "exclusive_reverse_multiple",
            [2.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 4.0],
            True,
            True,
        ),
    ]
    for name, values, expected, exclusive, reverse in cases:
      with self.subTest(name=name):
        self.assertAllClose(
            expected,
            self._cumprod_grad(values, exclusive=exclusive, reverse=reverse),
        )

  @parameterized.product(
      dtype=(dtypes.complex64, dtypes.complex128),
      exclusive=(False, True),
      reverse=(False, True),
  )
  def testCumprodGradientComplex(self, dtype, exclusive, reverse):
    tol = 2e-3 if dtype == dtypes.complex64 else 1e-6
    values = [
        [1.0 + 1.5j, 0.5 - 1.0j, 1.5 + 0.5j],
        [1.0 + 0.5j, 0.0 + 0.0j, 0.5 - 1.5j],
        [0.0 + 0.0j, 1.5 + 0.5j, 0.0 + 0.0j],
    ]
    x = constant_op.constant(values, dtype=dtype)

    def _cumprod(t):
      return math_ops.cumprod(t, axis=1, exclusive=exclusive, reverse=reverse)

    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(_cumprod, [x])
    )
    self.assertLess(err, tol)


@test_util.run_all_in_graph_and_eager_modes
class PowGradTest(test.TestCase):

  def test_zero_grad_tf_gradients(self):
    if context.executing_eagerly():
      self.skipTest("tf.gradients not supported in eager.")

    x = constant_op.constant([-1., 0., 1.])
    g = self.evaluate(gradients.gradients(math_ops.pow(x, 2), x)[0])
    self.assertAllClose([-2., 0., 2.], g)

  def test_zero_grad_tape(self):
    x = constant_op.constant([-1, 0., 1.])
    with backprop.GradientTape() as tape:
      tape.watch(x)
      g = tape.gradient(math_ops.pow(x, 2), x)
    g = self.evaluate(g)
    self.assertAllClose([-2., 0., 2.], g)

  def test_pow_grad_y_finite_when_forward_overflows(self):
    # Regression test for GitHub issue #126627 (b/555972764).
    cases = [
        (dtypes.float64, 2.0, 1024.0, 1.0, 1.2460659279417838e308),
        (dtypes.float64, 2.0, 1023.0, 2.0, 1.2460659279417838e308),
        (dtypes.float64, 8.0, 341.0, 0.25, 4.672747229781689e307),
        (dtypes.float64, 0.5, -1024.0, 1.0, -1.2460659279417838e308),
        (dtypes.float64, 2.0, 1025.0, 0.25, 6.230329639708919e307),
        (dtypes.float64, 1e307, 2.0, 0.0, 0.0),
        (dtypes.float32, 2.0, 128.0, 1.0, 2.3586576e38),
        (dtypes.bfloat16, 2.0, 128.0, 1.0, 2.3586576e38),
        (dtypes.float16, 1.0 + 2.0**-10, 11392.0, 512.0, 33696.0),
    ]
    for dtype, x_val, y_val, scale_val, expected in cases:
      with self.subTest(dtype=dtype, x=x_val, y=y_val, scale=scale_val):
        x = constant_op.constant(x_val, dtype=dtype)
        y = constant_op.constant(y_val, dtype=dtype)
        scale = constant_op.constant(scale_val, dtype=dtype)
        with backprop.GradientTape() as tape:
          tape.watch(y)
          z = math_ops.pow(x, y)
        gy = self.evaluate(tape.gradient(z, y, output_gradients=scale))
        self.assertTrue(np.isfinite(gy))
        rtol = 1e-2 if dtype == dtypes.bfloat16 else 1e-6
        self.assertAllClose(expected, gy, rtol=rtol)

    # Also verify elementwise masking across a mixed vector containing
    # overflowing, non-overflowing, x = 0 (including z = inf), x < 0
    # (including z = inf), and all z = NaN cases (y = NaN, x = NaN, and
    # x < 0 with non-integer y).
    x_vec = constant_op.constant(
        [2.0, 2.0, 0.0, 0.0, -2.0, -2.0, 2.0, np.nan, -2.0],
        dtype=dtypes.float64,
    )
    y_vec = constant_op.constant(
        [1024.0, 3.0, 2.0, -2.0, 2.0, 1024.0, np.nan, 2.0, 0.5],
        dtype=dtypes.float64,
    )
    with backprop.GradientTape() as tape:
      tape.watch(y_vec)
      z_vec = math_ops.pow(x_vec, y_vec)
    gy_vec = self.evaluate(tape.gradient(z_vec, y_vec))
    self.assertAllClose(
        [
            1.2460659279417838e308,
            8.0 * np.log(2.0),
            0.0,
            0.0,
            0.0,
            0.0,
            np.nan,
            np.nan,
            np.nan,
        ],
        gy_vec,
        rtol=1e-6,
    )

    # Verify empty-tensor (N = 0) shape preservation.
    x_empty = constant_op.constant([], dtype=dtypes.float64)
    y_empty = constant_op.constant([], dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(y_empty)
      z_empty = math_ops.pow(x_empty, y_empty)
    gy_empty = self.evaluate(tape.gradient(z_empty, y_empty))
    self.assertEqual(gy_empty.shape, (0,))

  def test_pow_grad_y_second_order_when_forward_overflows(self):
    for x_val, y_val, expected_ggy in [
        (2.0, 1024.0, 8.637070549523295e307),
        (1.5, 1751.0, 3.562063418193927e307),
    ]:
      with self.subTest(x=x_val, y=y_val):
        x = constant_op.constant(x_val, dtype=dtypes.float64)
        y = constant_op.constant(y_val, dtype=dtypes.float64)
        with backprop.GradientTape() as tape2:
          tape2.watch(y)
          with backprop.GradientTape() as tape1:
            tape1.watch(y)
            z = math_ops.pow(x, y)
          gy = tape1.gradient(z, y)
        ggy = self.evaluate(tape2.gradient(gy, y))
        self.assertTrue(np.isinf(self.evaluate(z)))
        self.assertTrue(np.isfinite(ggy))
        self.assertAllClose(expected_ggy, ggy, rtol=1e-6)

    # Also verify that when both x and y are watched (mixed second-order
    # gradient d^2z / dx dy) at a point where x^(y-1) also overflows (e.g.
    # x=2.0, y=1025.0), the unselected z branch does not inject 0 * inf = NaN.
    x2 = constant_op.constant(2.0, dtype=dtypes.float64)
    y2 = constant_op.constant(1025.0, dtype=dtypes.float64)
    scale2 = constant_op.constant(2.0**-15, dtype=dtypes.float64)
    with backprop.GradientTape() as tape_outer:
      tape_outer.watch([x2, y2])
      with backprop.GradientTape() as tape_inner:
        tape_inner.watch([x2, y2])
        z2 = math_ops.pow(x2, y2)
      _, gy2 = tape_inner.gradient(z2, [x2, y2], output_gradients=scale2)
    dgydx, dgydy = self.evaluate(tape_outer.gradient(gy2, [x2, y2]))
    self.assertFalse(np.isnan(dgydx))
    self.assertTrue(np.isfinite(dgydx))
    self.assertAllClose(3.9032448403173547e306, dgydx, rtol=1e-6)
    self.assertTrue(np.isfinite(dgydy))

  def test_pow_grad_x_zero_base_zero_exponent(self):
    # d/dx x**0 is 0 everywhere, including x = 0 where x**(y - 1) is inf.
    for dtype in [
        dtypes.float16,
        dtypes.bfloat16,
        dtypes.float32,
        dtypes.float64,
    ]:
      with self.subTest(dtype=dtype):
        x = constant_op.constant([0.0, -0.0, 0.0, 2.0], dtype=dtype)
        y = constant_op.constant([0.0, 0.0, 1.0, 0.0], dtype=dtype)
        with backprop.GradientTape() as tape:
          tape.watch([x, y])
          z = math_ops.pow(x, y)
        gx = self.evaluate(tape.gradient(z, x))
        self.assertAllEqual([0.0, 0.0, 1.0, 0.0], gx)

        # Scalar exponent with only x watched.
        x1 = constant_op.constant([0.0, 1.0], dtype=dtype)
        y1 = constant_op.constant(0.0, dtype=dtype)
        with backprop.GradientTape() as tape:
          tape.watch(x1)
          z1 = math_ops.pow(x1, y1)
        gx1 = self.evaluate(tape.gradient(z1, x1))
        self.assertAllEqual([0.0, 0.0], gx1)

    # A nonzero exponent below 1 keeps the infinite slope, and NaN
    # still propagates.
    x = constant_op.constant([0.0, np.nan], dtype=dtypes.float64)
    y = constant_op.constant([0.5, 0.0], dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      z = math_ops.pow(x, y)
    gx = self.evaluate(tape.gradient(z, x))
    self.assertTrue(np.isposinf(gx[0]))
    self.assertTrue(np.isnan(gx[1]))


@test_util.run_all_in_graph_and_eager_modes
class NextAfterTest(test.TestCase):

  def _nextafter_gradient(self, x1, x2):
    with backprop.GradientTape() as tape:
      tape.watch(x1)
      tape.watch(x2)
      y = math_ops.nextafter(x1, x2)
      return tape.gradient(y, [x1, x2])

  def testBasic(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      x1 = constant_op.constant(0.1, dtype=dtype)
      x2 = constant_op.constant(3.1, dtype=dtype)
      dx1, dx2 = self._nextafter_gradient(x1, x2)
      expected_dx1 = constant_op.constant(1, dtype=dtype)
      expected_dx2 = constant_op.constant(0, dtype=dtype)
      self.assertAllClose(expected_dx1, dx1)
      self.assertAllClose(expected_dx2, dx2)

  def testDynamicShapes(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      default_x1 = constant_op.constant(0.1, dtype=dtype)
      default_x2 = constant_op.constant(3.1, dtype=dtype)
      x1 = array_ops.placeholder_with_default(default_x1, shape=None)
      x2 = array_ops.placeholder_with_default(default_x2, shape=None)
      dx1, dx2 = self._nextafter_gradient(x1, x2)
      expected_dx1 = constant_op.constant(1, dtype=dtype)
      expected_dx2 = constant_op.constant(0, dtype=dtype)
      self.assertAllClose(expected_dx1, dx1)
      self.assertAllClose(expected_dx2, dx2)

  def testWithGradientChecker(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      with self.cached_session():
        x1 = np.array([-1, 0, 1, 2, 3], dtype=dtype.as_numpy_dtype)
        x2 = np.array([2, 2, 2, 2, 2], dtype=dtype.as_numpy_dtype)
        err = gradient_checker_v2.max_error(
            *gradient_checker_v2.compute_gradient(
                lambda x: math_ops.nextafter(x, x2), [x1]))  # pylint: disable=cell-var-from-loop
        self.assertLess(err, 1e-3)

  def testBroadcastingWithGradientChecker(self):
    for dtype in [dtypes.float32, dtypes.float64]:
      with self.cached_session():
        x1 = np.array([-1, 0, 1, 2, 3], dtype=dtype.as_numpy_dtype)
        x2 = np.array([2], dtype=dtype.as_numpy_dtype)
        err = gradient_checker_v2.max_error(
            *gradient_checker_v2.compute_gradient(
                lambda x: math_ops.nextafter(x, x2), [x1]))  # pylint: disable=cell-var-from-loop
        self.assertLess(err, 1e-3)


class IgammaGradTest(test.TestCase):

  def _x_grad(self, op, a, x):
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = op(a, x)
    return self.evaluate(tape.gradient(y, x))

  @test_util.run_in_graph_and_eager_modes
  def testIgammaGradXNonZero(self):
    # Interior point: d/dx igamma(a, x) = x^(a-1) * e^-x / Gamma(a).
    for dtype in [dtypes.float32, dtypes.float64]:
      a = constant_op.constant(2.0, dtype=dtype)
      x = constant_op.constant(1.5, dtype=dtype)
      xgrad = self._x_grad(math_ops.igamma, a, x)
      expected = np.array(1.5 * np.exp(-1.5), dtype=dtype.as_numpy_dtype)
      self.assertAllClose(expected, xgrad)

  @test_util.run_in_graph_and_eager_modes
  def testIgammaGradXAtZero(self):
    # igamma(1, x) = 1 - e^-x, so d/dx at (a=1, x=0) is e^0 = 1 (not NaN).
    # For a > 1 the derivative is 0; for a < 1 it diverges to +inf.
    for dtype in [dtypes.float32, dtypes.float64]:
      a = constant_op.constant([0.5, 1.0, 1.5, 2.0], dtype=dtype)
      x = constant_op.constant([0.0, 0.0, 0.0, 0.0], dtype=dtype)
      xgrad = self._x_grad(math_ops.igamma, a, x)
      self.assertAllClose(
          np.array([np.inf, 1.0, 0.0, 0.0], dtype=dtype.as_numpy_dtype), xgrad
      )

  @test_util.run_in_graph_and_eager_modes
  def testIgammacGradXAtZero(self):
    # igammac(a, x) = 1 - igamma(a, x), so its x-gradient is the negation;
    # _IgammacGrad delegates to _IgammaGrad and inherits the same fix.
    for dtype in [dtypes.float32, dtypes.float64]:
      a = constant_op.constant([0.5, 1.0, 1.5, 2.0], dtype=dtype)
      x = constant_op.constant([0.0, 0.0, 0.0, 0.0], dtype=dtype)
      xgrad = self._x_grad(math_ops.igammac, a, x)
      self.assertAllClose(
          np.array([-np.inf, -1.0, 0.0, 0.0], dtype=dtype.as_numpy_dtype), xgrad
      )

  @test_util.run_in_graph_and_eager_modes
  def testIgammaGradNumericalJacobian(self):
    # d/dx igamma(1, x) tends to e^-x near the singular boundary x=0. Compare
    # the analytic x-gradient against a numerical Jacobian at a small positive
    # x. The step must stay below x: the central difference evaluates igamma at
    # x - delta, and igamma is NaN for negative x, so a larger step would leave
    # the valid domain.
    for dtype in [dtypes.float32, dtypes.float64]:
      a = constant_op.constant(1.0, dtype=dtype)
      x = constant_op.constant([1e-6], dtype=dtype)
      grad = gradient_checker_v2.compute_gradient(
          lambda x: math_ops.igamma(a, x), [x], delta=1e-7
      )  # pylint: disable=cell-var-from-loop
      err = gradient_checker_v2.max_error(*grad)
      self.assertLess(err, 1e-3)


class TanhGradFloat64PrecisionTest(test.TestCase):
  """Regression tests for GitHub issues #126524 and #126637.

  tf.math.tanh / tf.nn.tanh used to return 0.0 for the gradient at float64
  inputs with |x| >= ~19 because the C++ TanhGrad kernel computed
  grad*(1 - y*y) using the rounded output y=tanh(x), which equals ±1.0 at
  the tail, making 1-y*y = 0.  The fix uses the input x directly.
  """

  def _expected_tanh_grad(self, x_val):
    """Analytic tanh derivative: 4*exp(-2|x|) / (1 + exp(-2|x|))^2."""
    two_abs_x = 2.0 * abs(x_val)
    e = math.exp(-two_abs_x)
    return 4.0 * e / (1.0 + e) ** 2

  @test_util.run_in_graph_and_eager_modes
  def testTanhGradFloat64TailPositive(self):
    """Gradient must be finite and correct at x=+20.0 (float64)."""
    x = constant_op.constant(20.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.tanh(x)
    g = float(self.evaluate(tape.gradient(y, x)))
    expected = self._expected_tanh_grad(20.0)
    self.assertNotEqual(
        g, 0.0, msg="Gradient must not be zero at x=20.0 (float64)"
    )
    self.assertNear(
        g,
        expected,
        err=expected * 1e-6,
        msg=f"Expected ~{expected:.6e}, got {g:.6e}",
    )

  @test_util.run_in_graph_and_eager_modes
  def testTanhGradFloat64TailNegative(self):
    """Gradient must be finite and correct at x=-20.0 (float64)."""
    x = constant_op.constant(-20.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.tanh(x)
    g = float(self.evaluate(tape.gradient(y, x)))
    expected = self._expected_tanh_grad(-20.0)
    self.assertNotEqual(
        g, 0.0, msg="Gradient must not be zero at x=-20.0 (float64)"
    )
    self.assertNear(
        g,
        expected,
        err=expected * 1e-6,
        msg=f"Expected ~{expected:.6e}, got {g:.6e}",
    )

  @test_util.run_in_graph_and_eager_modes
  def testTanhGradFloat64NearZeroUnchanged(self):
    """Gradient at x=1.0 must still be correct (standard range, float64)."""
    x = constant_op.constant(1.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.tanh(x)
    g = float(self.evaluate(tape.gradient(y, x)))
    expected = self._expected_tanh_grad(1.0)
    self.assertNear(
        g,
        expected,
        err=expected * 1e-12,
        msg=f"Standard range broken: expected ~{expected:.6e}, got {g:.6e}",
    )

  @test_util.run_in_graph_and_eager_modes
  def testTanhGradFloat32UnchangedAtTail(self):
    """Float32 path must still pass through C++ kernel (no regression)."""
    x = constant_op.constant(20.0, dtype=dtypes.float32)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.tanh(x)
    g = float(self.evaluate(tape.gradient(y, x)))
    # float32 tanh(20) rounds to 1.0, so grad = 0.0 is expected (kernel
    # precision limit), but must not raise an exception.
    self.assertIsNotNone(g)

  @test_util.run_in_graph_and_eager_modes
  def testTanhGradFloat64ViaGradientChecker(self):
    """Gradient checker must pass for float64 over a range with the tail."""
    xs = np.array([-20.0, -10.0, -1.0, 0.0, 1.0, 10.0, 20.0], dtype=np.float64)
    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(math_ops.tanh, [xs])
    )
    # Central finite difference with default delta=1/1024 has an O(delta^2)
    # truncation error of ~3.18e-7 at x=0. 1e-4 accounts for finite-difference
    # approximation while maintaining high precision.
    self.assertLess(
        err,
        1e-4,
        msg=f"Gradient checker failed for tanh float64: err={err}",
    )

  @test_util.run_v2_only
  def testTanhGradEagerDoesNotCrash(self):
    """In eager mode (TF2), gradient computation must not raise TypeError."""
    x = constant_op.constant(2.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.tanh(x)
    g = tape.gradient(y, x)
    self.assertIsNotNone(g)


class SigmoidGradFloat64PrecisionTest(test.TestCase):
  """Regression tests for GitHub issues #126060 and #126631.

  tf.math.sigmoid / tf.nn.sigmoid used to return 0.0 for the gradient at
  float64 inputs once x reached about +37, because the C++ SigmoidGrad kernel
  computed grad*y*(1 - y) from the rounded forward value `y`. At that point
  `y` rounds to 1.0 while the derivative `exp(-x)` is still representable, so
  `1 - y` is exactly 0 and the gradient is silently zeroed. The float64 path
  now computes the equivalent factor `sigmoid(-x)`, which avoids the
  subtraction; the other dtypes keep using the kernel unchanged. The branch
  lives in the registered `Sigmoid` gradient rather than in the op itself, so
  the op type of `tf.nn.sigmoid` stays `Sigmoid` and `tf.raw_ops.Sigmoid` is
  covered too.
  """

  def _expected_sigmoid_grad(self, x_val):
    """Analytic sigmoid derivative: exp(-|x|) / (1 + exp(-|x|))^2."""
    e = math.exp(-abs(x_val))
    return e / (1.0 + e) ** 2

  @test_util.run_in_graph_and_eager_modes
  def testSigmoidGradFloat64TailPositive(self):
    """Gradient must be finite and correct at x=+50.0 (float64)."""
    x = constant_op.constant(50.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.sigmoid(x)
    g = float(self.evaluate(tape.gradient(y, x)))
    expected = self._expected_sigmoid_grad(50.0)
    self.assertNotEqual(
        g, 0.0, msg="Gradient must not be zero at x=50.0 (float64)"
    )
    self.assertNear(
        g,
        expected,
        err=expected * 1e-10,
        msg=f"Expected ~{expected:.6e}, got {g:.6e}",
    )

  @test_util.run_in_graph_and_eager_modes
  def testSigmoidGradFloat64TailNegative(self):
    """Gradient at x=-50.0 must stay correct (float64)."""
    x = constant_op.constant(-50.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.sigmoid(x)
    g = float(self.evaluate(tape.gradient(y, x)))
    expected = self._expected_sigmoid_grad(-50.0)
    self.assertNear(
        g,
        expected,
        err=expected * 1e-10,
        msg=f"Expected ~{expected:.6e}, got {g:.6e}",
    )

  @test_util.run_in_graph_and_eager_modes
  def testSigmoidGradFloat64ReportedValues(self):
    """The two values reported in #126631 and #126060."""
    for value, expected in [
        (37.42994775023705, 5.551115123125775e-17),
        (50.0, 1.928749847963918e-22),
    ]:
      x = constant_op.constant(value, dtype=dtypes.float64)
      with backprop.GradientTape() as tape:
        tape.watch(x)
        y = math_ops.sigmoid(x)
      g = float(self.evaluate(tape.gradient(y, x)))
      self.assertNear(
          g,
          expected,
          err=expected * 1e-10,
          msg=f"x={value!r}: expected ~{expected:.6e}, got {g:.6e}",
      )

  @test_util.run_in_graph_and_eager_modes
  def testSigmoidGradFloat64NearZeroUnchanged(self):
    """Gradient at x=1.0 must still be correct (standard range, float64)."""
    x = constant_op.constant(1.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.sigmoid(x)
    g = float(self.evaluate(tape.gradient(y, x)))
    expected = self._expected_sigmoid_grad(1.0)
    self.assertNear(
        g,
        expected,
        err=expected * 1e-12,
        msg=f"Standard range broken: expected ~{expected:.6e}, got {g:.6e}",
    )

  @test_util.run_in_graph_and_eager_modes
  def testSigmoidGradFloat64HigherOrder(self):
    """Second and third derivatives must keep their sign in both tails."""
    values = np.array([-50.0, 50.0])
    x = constant_op.constant(values, dtype=dtypes.float64)
    with backprop.GradientTape() as third_tape:
      third_tape.watch(x)
      with backprop.GradientTape() as second_tape:
        second_tape.watch(x)
        with backprop.GradientTape() as first_tape:
          first_tape.watch(x)
          y = math_ops.sigmoid(x)
        first = first_tape.gradient(y, x)
      second = second_tape.gradient(first, x)
    third = third_tape.gradient(second, x)

    e = np.exp(-np.abs(values))
    expected_first = e / (1.0 + e) ** 2
    expected_second = -expected_first * np.tanh(values / 2.0)
    expected_third = expected_first * (1.0 - 6.0 * expected_first)
    self.assertAllClose(
        expected_first, self.evaluate(first), rtol=1e-12, atol=0.0
    )
    self.assertAllClose(
        expected_second, self.evaluate(second), rtol=1e-12, atol=0.0
    )
    self.assertAllClose(
        expected_third, self.evaluate(third), rtol=1e-12, atol=0.0
    )

  def testSigmoidGraphOpTypeByDtype(self):
    """Both dtypes keep the `Sigmoid` op; the float64 branch is in the grad."""
    with ops.Graph().as_default():
      x32 = constant_op.constant(20.0, dtype=dtypes.float32)
      self.assertEqual(math_ops.sigmoid(x32).op.type, "Sigmoid")
      x64 = constant_op.constant(20.0, dtype=dtypes.float64)
      self.assertEqual(math_ops.sigmoid(x64).op.type, "Sigmoid")

  @test_util.run_in_graph_and_eager_modes
  def testSigmoidGradFloat64ViaGradientChecker(self):
    """Gradient checker must pass for float64 over a range with the tail."""
    xs = np.array([-40.0, -20.0, -1.0, 0.0, 1.0, 20.0, 40.0], dtype=np.float64)
    err = gradient_checker_v2.max_error(
        *gradient_checker_v2.compute_gradient(math_ops.sigmoid, [xs])
    )
    # The finite difference uses delta=1/1024, whose O(delta^2) truncation
    # error dominates here (~2e-8 at x=0). The tail contributes nothing to the
    # error because the analytic derivative there is below 1e-17.
    self.assertLess(
        err, 1e-6, msg=f"Gradient checker failed for sigmoid: err={err}"
    )

  @test_util.run_v2_only
  def testSigmoidGradEagerDoesNotCrash(self):
    """In eager mode (TF2), gradient computation must not raise TypeError."""
    x = constant_op.constant(2.0, dtype=dtypes.float64)
    with backprop.GradientTape() as tape:
      tape.watch(x)
      y = math_ops.sigmoid(x)
    g = tape.gradient(y, x)
    self.assertIsNotNone(g)


if __name__ == "__main__":
  test.main()
