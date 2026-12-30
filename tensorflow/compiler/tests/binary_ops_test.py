# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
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
"""Test cases for binary operators."""

import itertools

import numpy as np

from tensorflow.compiler.tests import xla_test
from tensorflow.python.eager import def_function
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import bitwise_ops
from tensorflow.python.ops import gen_array_ops
from tensorflow.python.ops import gen_math_ops
from tensorflow.python.ops import gen_nn_ops
from tensorflow.python.ops import gradients_impl
from tensorflow.python.ops import math_ops
from tensorflow.python.ops import nn_ops
from tensorflow.python.platform import googletest


class BinaryOpsTest(xla_test.XLATestCase):
  """Test cases for binary operators."""

  def _testBinary(self,
                  op,
                  a,
                  b,
                  expected,
                  equality_test=None,
                  rtol=None,
                  atol=None):
    with self.session() as session:
      with self.test_scope():
        pa = array_ops.placeholder(dtypes.as_dtype(a.dtype), a.shape, name="a")
        pb = array_ops.placeholder(dtypes.as_dtype(b.dtype), b.shape, name="b")
        output = op(pa, pb)
      result = session.run(output, {pa: a, pb: b})
      if equality_test is None:
        equality_test = self.assertAllCloseAccordingToType
      if rtol is None:
        rtol = 1e-15 if a.dtype == np.float64 else 1e-3
      if atol is None:
        atol = 1e-15 if a.dtype == np.float64 else 1e-6
      equality_test(result, expected, rtol=rtol, atol=atol)

  def _testSymmetricBinary(self, op, a, b, expected, equality_test=None):
    self._testBinary(op, a, b, expected, equality_test)
    self._testBinary(op, b, a, expected, equality_test)

  def ListsAreClose(self, result, expected, rtol, atol):
    """Tests closeness of two lists of floats."""
    self.assertEqual(len(result), len(expected))
    for i in range(len(result)):
      self.assertAllCloseAccordingToType(
          result[i], expected[i], rtol=rtol, atol=atol)

  def testFloatOps(self):
    for dtype in self.float_types:
      if dtype == dtypes.bfloat16.as_numpy_dtype:
        a = -1.01
        b = 4.1
      else:
        a = -1.001
        b = 4.01

      self._testBinary(
          lambda x, y: math_ops.approximate_equal(x, y, tolerance=0.0001),
          np.array([[[[-1, 2.00009999], [-3, b]]]], dtype=dtype),
          np.array([[[[a, 2], [-3.00009, 4]]]], dtype=dtype),
          expected=np.array([[[[False, True], [True, False]]]], dtype=dtype))

      self._testBinary(
          gen_math_ops.real_div,
          np.array([3, 3, -1.5, -8, 44], dtype=dtype),
          np.array([2, -2, 7, -4, 0], dtype=dtype),
          expected=np.array(
              [1.5, -1.5, -0.2142857, 2, float("inf")], dtype=dtype),
          rtol=1e-6,
          atol=1e-8)

      self._testBinary(
          math_ops.atan2,
          np.array([0, np.sqrt(2), 1, np.sqrt(2), 0], dtype),
          np.array([1, np.sqrt(2), 0, -np.sqrt(2), -1], dtype),
          expected=np.array([0, np.pi / 4, np.pi / 2, np.pi * 3 / 4, np.pi],
                            dtype=dtype))

      self._testBinary(
          gen_math_ops.reciprocal_grad,
          np.array([4, -3, -2, 1], dtype=dtype),
          np.array([5, -6, 7, -8], dtype=dtype),
          expected=np.array([-80, 54, -28, 8], dtype=dtype))

      self._testBinary(
          gen_math_ops.sigmoid_grad,
          np.array([4, 3, 2, 1], dtype=dtype),
          np.array([5, 6, 7, 8], dtype=dtype),
          expected=np.array([-60, -36, -14, 0], dtype=dtype))

      self._testBinary(
          gen_math_ops.rsqrt_grad,
          np.array([4, 3, 2, 1], dtype=dtype),
          np.array([5, 6, 7, 8], dtype=dtype),
          expected=np.array([-160, -81, -28, -4], dtype=dtype))

      self._testBinary(
          gen_math_ops.sqrt_grad,
          np.array([4, 3, 2, 1], dtype=dtype),
          np.array([5, 6, 7, 8], dtype=dtype),
          expected=np.array([0.625, 1, 1.75, 4], dtype=dtype))

      self._testBinary(
          gen_nn_ops.softplus_grad,
          np.array([4, 3, 2, 1], dtype=dtype),
          np.array([5, 6, 7, 8], dtype=dtype),
          expected=np.array([3.97322869, 2.99258232, 1.99817801, 0.99966466],
                            dtype=dtype),
          rtol=1e-4,
          atol=1e-8)

      self._testBinary(
          gen_nn_ops.softsign_grad,
          np.array([4, 3, 2, 1], dtype=dtype),
          np.array([5, 6, 7, 8], dtype=dtype),
          expected=np.array([0.11111111, 0.06122449, 0.03125, 0.01234568],
                            dtype=dtype),
          rtol=1e-6,
          atol=1e-8)

      self._testBinary(
          gen_math_ops.tanh_grad,
          np.array([4, 3, 2, 1], dtype=dtype),
          np.array([5, 6, 7, 8], dtype=dtype),
          expected=np.array([-75, -48, -21, 0], dtype=dtype))

      self._testBinary(
          gen_nn_ops.elu_grad,
          np.array([1, 2, 3, 4, 5, 6, 1], dtype=dtype),
          np.array([-0.6, -0.4, -0.2, 0, 0.2, 0.4, np.nan], dtype=dtype),
          expected=np.array([0.4, 1.2, 2.4, 4, 5, 6, np.nan], dtype=dtype),
      )

      self._testBinary(
          gen_nn_ops.selu_grad,
          np.array([1, 2, 3, 4, 5, 6, 1], dtype=dtype),
          np.array([-0.6, -0.4, -0.2, 0.2, 0.4, 0.6, np.nan], dtype=dtype),
          expected=np.array(
              [
                  1.158099340847,
                  2.7161986816948,
                  4.67429802254,
                  4.202803949422,
                  5.2535049367774,
                  6.30420592413,
                  np.nan,
              ],
              dtype=dtype,
          ),
          rtol=1e-10,
          atol=1e-10,
      )

      self._testBinary(
          gen_nn_ops.relu6_grad,
          np.array([1, 2, 3, 4, 5, 6, 1], dtype=dtype),
          np.array([-1, 0, 2, 5, 6, 8, np.nan], dtype=dtype),
          expected=np.array([0, 0, 3, 4, 0, 0, np.nan], dtype=dtype),
      )

      def leaky_relu_grad_fn(grad, feat):
        return gen_nn_ops.leaky_relu_grad(grad, feat, alpha=0.2)

      self._testBinary(
          leaky_relu_grad_fn,
          np.array([1, 2, 3, 4, 1], dtype=dtype),
          np.array([-2, 0, 3, 5, np.nan], dtype=dtype),
          expected=np.array([0.2, 0.4, 3, 4, np.nan], dtype=dtype),
          rtol=1e-8,
          atol=1e-8,
      )

      self._testBinary(
          gen_nn_ops.relu_grad,
          np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=dtype),
          np.array([0, 0, 0, 0, 0, 0.1, 0.3, 0.5, 0.7, 0.9], dtype=dtype),
          expected=np.array([0, 0, 0, 0, 0, 6, 7, 8, 9, 10], dtype=dtype))

      self._testBinary(
          gen_nn_ops.relu6_grad,
          np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=dtype),
          np.array([0, 0, 0, 0, 0, 0.1, 0.3, 0.5, 0.7, 0.9, 6.1, 10.0],
                   dtype=dtype),
          expected=np.array([0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 0, 0], dtype=dtype))

      self._testBinary(
          gen_nn_ops.leaky_relu_grad,
          np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=dtype),
          np.array([0, 0, 0, 0, 0, 0.1, 0.3, 0.5, 0.7, 0.9], dtype=dtype),
          expected=np.array([0.2, 0.4, 0.6, 0.8, 1, 6, 7, 8, 9, 10],
                            dtype=dtype),
          rtol=1e-8,
          atol=1e-8)

      self._testBinary(
          gen_nn_ops.softmax_cross_entropy_with_logits,
          np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=dtype),
          np.array([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], dtype=dtype),
          expected=[
              np.array([1.44019, 2.44019], dtype=dtype),
              np.array([[-0.067941, -0.112856, -0.063117, 0.243914],
                        [-0.367941, -0.212856, 0.036883, 0.543914]],
                       dtype=dtype),
          ],
          equality_test=self.ListsAreClose,
          rtol=1e-4,
          atol=1e-8)

      # Check -inf logits doesn't create NaNs.
      self._testBinary(
          gen_nn_ops.sparse_softmax_cross_entropy_with_logits,
          np.array([[-np.inf, 0.]], dtype=dtype),
          np.array([1], dtype=np.int32),
          expected=[
              np.array([0.], dtype=dtype),
              np.array([[0., 0.]], dtype=dtype)
          ],
          equality_test=self.ListsAreClose,
          rtol=1e-4,
          atol=1e-8)

      # TODO(b/68813416): Fails with bfloat16.
      if dtype != dtypes.bfloat16.as_numpy_dtype:
        self._testBinary(
            gen_nn_ops.sparse_softmax_cross_entropy_with_logits,
            np.array([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8],
                      [0.9, 1.0, 1.1, 1.2]],
                     dtype=dtype),
            np.array([2, 1, 7], dtype=np.int32),
            expected=[
                np.array([1.342536, 1.442536, np.nan], dtype=dtype),
                np.array([[0.213838, 0.236328, -0.738817, 0.288651],
                          [0.213838, -0.763672, 0.261183, 0.288651],
                          [np.nan, np.nan, np.nan, np.nan]],
                         dtype=dtype),
            ],
            equality_test=self.ListsAreClose,
            rtol=1e-5,
            atol=1e-8)

      # TF doesn't define these for bf16.
      if dtype != dtypes.bfloat16.as_numpy_dtype:
        self._testBinary(
            gen_math_ops.xdivy,
            np.array([0, 4, 3, 2, 1, 0], dtype=dtype),
            np.array([[0, 5, 6, 7, 8, float("NaN")]], dtype=dtype),
            expected=np.array([[0, 0.8, 0.5, 0.285714, 0.125, 0]], dtype=dtype),
            rtol=1e-6,
            atol=1e-6)

        self._testBinary(
            gen_math_ops.xlogy,
            np.array([0, 4, 3, 2, 1, 0], dtype=dtype),
            np.array([[0, 5, 6, 7, 8, float("NaN")]], dtype=dtype),
            expected=np.array([[0, 6.437752, 5.375278, 3.89182, 2.079442, 0]],
                              dtype=dtype),
            rtol=1e-4,
            atol=1e-6)

        self._testBinary(
            gen_math_ops.xlog1py,
            np.array([0, 4, 3, 2, 1, 0], dtype=dtype),
            np.array([[-1, 5, 6, 7, 8, float("NaN")]], dtype=dtype),
            expected=np.array([[0, 7.167038, 5.837730, 4.158883, 2.197225, 0]],
                              dtype=dtype),
            rtol=1e-4,
            atol=1e-6)

  def testUnaryGradOpsWithZeroUpstreamGradient(self):
    for dtype in self.float_types | self.complex_types:
      y = np.array([0, np.inf, np.nan, 4], dtype=dtype)
      dy = np.array([0, 0, 0, 5], dtype=dtype)
      self._testBinary(
          gen_math_ops.reciprocal_grad,
          y,
          dy,
          expected=np.array([0, 0, 0, -80], dtype=dtype),
      )
      self._testBinary(
          gen_math_ops.rsqrt_grad,
          y,
          dy,
          expected=np.array([0, 0, 0, -160], dtype=dtype),
      )
      self._testBinary(
          gen_math_ops.sqrt_grad,
          y,
          dy,
          expected=np.array([0, 0, 0, 0.625], dtype=dtype),
      )

  def testIntOps(self):
    for dtype in self.signed_int_types:
      self._testBinary(
          gen_math_ops.truncate_div,
          np.array([3, 3, -1, -9, -8], dtype=dtype),
          np.array([2, -2, 7, 2, -4], dtype=dtype),
          expected=np.array([1, -1, 0, -4, 2], dtype=dtype))
      self._testSymmetricBinary(
          bitwise_ops.bitwise_and,
          np.array([0b1, 0b101, 0b1000], dtype=dtype),
          np.array([0b0, 0b101, 0b1001], dtype=dtype),
          expected=np.array([0b0, 0b101, 0b1000], dtype=dtype))
      self._testSymmetricBinary(
          bitwise_ops.bitwise_or,
          np.array([0b1, 0b101, 0b1000], dtype=dtype),
          np.array([0b0, 0b101, 0b1001], dtype=dtype),
          expected=np.array([0b1, 0b101, 0b1001], dtype=dtype))
      self._testSymmetricBinary(
          bitwise_ops.bitwise_xor,
          np.array([0b1, 0b111, 0b1100], dtype=dtype),
          np.array([0b0, 0b101, 0b1001], dtype=dtype),
          expected=np.array([0b1, 0b010, 0b0101], dtype=dtype))

      lhs = np.array([0, 5, 3, 14], dtype=dtype)
      rhs = np.array([5, 0, 7, 11], dtype=dtype)
      self._testBinary(
          bitwise_ops.left_shift, lhs, rhs, expected=np.left_shift(lhs, rhs))
      self._testBinary(
          bitwise_ops.right_shift, lhs, rhs, expected=np.right_shift(lhs, rhs))

      if dtype in [np.int8, np.int16, np.int32, np.int64]:
        lhs = np.array([-1, -5, -3, -14, -2], dtype=dtype)
        rhs = np.array([5, 0, 1, 11, 36], dtype=dtype)
        # HLO has saturating shift behavior.
        bits = np.ceil(
            np.log(np.iinfo(dtype).max - np.iinfo(dtype).min) / np.log(2))
        expected = [
            np.right_shift(l, r) if r < bits else np.sign(l)
            for l, r in zip(lhs, rhs)
        ]
        self._testBinary(bitwise_ops.right_shift, lhs, rhs, expected=expected)

  def testAdd(self):
    for dtype in self.numeric_types:
      self._testBinary(
          math_ops.add,
          np.array([1, 2, 0], dtype=dtype),
          np.array([10, 20, 0], dtype=dtype),
          expected=np.array([11, 22, 0], dtype=dtype))
      self._testBinary(
          math_ops.add,
          dtype(5),
          np.array([1, 2], dtype=dtype),
          expected=np.array([6, 7], dtype=dtype))
      self._testBinary(
          math_ops.add,
          np.array([[1], [2]], dtype=dtype),
          dtype(7),
          expected=np.array([[8], [9]], dtype=dtype))

      if dtype not in self.int_types:
        self._testBinary(
            math_ops.add,
            np.array([1.9131952969218875, 1.596299504298079], dtype=dtype),
            np.array([1.1137667913355869, 1.7186636469261405], dtype=dtype),
            expected=np.array([3.0269620882574744, 3.3149631512242195],
                              dtype=dtype))

  def testMultiply(self):
    for dtype in self.numeric_types:
      self._testBinary(
          math_ops.multiply,
          np.array([1, 20], dtype=dtype),
          np.array([10, 2], dtype=dtype),
          expected=np.array([10, 40], dtype=dtype))
      self._testBinary(
          math_ops.multiply,
          dtype(5),
          np.array([1, 20], dtype=dtype),
          expected=np.array([5, 100], dtype=dtype))
      self._testBinary(
          math_ops.multiply,
          np.array([[10], [2]], dtype=dtype),
          dtype(7),
          expected=np.array([[70], [14]], dtype=dtype))

      if dtype not in self.int_types:
        self._testBinary(
            math_ops.multiply,
            np.array([1.9131952969218875, 1.596299504298079], dtype=dtype),
            np.array([1.1137667913355869, 1.7186636469261405], dtype=dtype),
            expected=np.array([2.130853387051026, 2.743501927643327],
                              dtype=dtype),
            rtol=1e-14)

  def testPow(self):
    for dtype in self.float_types:
      rtol = 1e-14 if dtype == np.float64 else None

      self._testBinary(
          math_ops.pow, dtype(3), dtype(4), expected=dtype(81), rtol=rtol)

      self._testBinary(
          math_ops.pow,
          np.array([1, 2], dtype=dtype),
          np.zeros(shape=[0, 2], dtype=dtype),
          expected=np.zeros(shape=[0, 2], dtype=dtype),
          rtol=rtol)
      self._testBinary(
          math_ops.pow,
          np.array([10, 4], dtype=dtype),
          np.array([2, 3], dtype=dtype),
          expected=np.array([100, 64], dtype=dtype),
          rtol=rtol)
      self._testBinary(
          math_ops.pow,
          dtype(2),
          np.array([3, 4], dtype=dtype),
          expected=np.array([8, 16], dtype=dtype),
          rtol=rtol)
      self._testBinary(
          math_ops.pow,
          np.array([[2], [3]], dtype=dtype),
          dtype(4),
          expected=np.array([[16], [81]], dtype=dtype),
          rtol=rtol)

  def testIntegerPowWithConstantExponent(self):
    for dtype in self.signed_int_types:

      def run_pow(x, exponent, shape=None, dtype=dtype):

        @def_function.function(jit_compile=True)
        def pow_with_exponent(x):
          return math_ops.pow(x, constant_op.constant(exponent, dtype=dtype))

        with self.session() as sess:
          with self.device_scope():
            px = array_ops.placeholder(
                dtype, shape=np.shape(x) if shape is None else shape
            )
            output = pow_with_exponent(px)
          return sess.run(output, {px: np.array(x, dtype=dtype)})

      with self.subTest(dtype=dtype):
        x = [-2, 3, 1, -1]
        for base in (x, 2):
          for exponent in (-1, -3, [2, -1, 2, 2]):
            with self.assertRaisesRegex(
                errors.InvalidArgumentError,
                "Integers to negative integer powers are not allowed",
            ):
              run_pow(base, exponent)

        with self.assertRaisesRegex(
            errors.InvalidArgumentError,
            r"Incompatible shapes: \[2\] vs\. \[3\]",
        ):
          run_pow([2, 3], [-1, -1, -1], shape=[None])

        self.assertAllEqual(run_pow(x, [0, 1, 2, 3]), [1, 3, 1, -1])
        self.assertAllEqual(run_pow(x, 2), [4, 9, 1, 1])
        # Like the TF kernels, an empty result doesn't check the exponent.
        self.assertAllEqual(run_pow(np.zeros([0]), -1), np.zeros([0]))
        self.assertAllEqual(run_pow(np.zeros([3, 0]), [[-1]]), np.zeros([3, 0]))

        if "GPU" not in self.device and "TPU" not in self.device:

          @def_function.function(jit_compile=True)
          def pow_dynamic_empty(a, mask):
            empty = array_ops.boolean_mask(a, mask)
            return math_ops.pow(empty, constant_op.constant(-1, dtype=dtype))

          with self.session() as sess:
            with self.device_scope():
              pa = array_ops.placeholder(dtype, shape=[2])
              pmask = array_ops.placeholder(dtypes.bool, shape=[2])
              dyn_out = pow_dynamic_empty(pa, pmask)
            self.assertAllEqual(
                sess.run(
                    dyn_out,
                    {
                        pa: np.array([2, 3], dtype=dtype),
                        pmask: np.array([False, False]),
                    },
                ),
                np.zeros([0], dtype=dtype),
            )

  def testNumericOps(self):
    for dtype in self.numeric_types:
      self._testBinary(
          math_ops.subtract,
          np.array([1, 20, 100], dtype=dtype),
          np.array([1, 2, 1], dtype=dtype),
          expected=np.array([0, 18, 99], dtype=dtype))
      self._testBinary(
          math_ops.subtract,
          dtype(5),
          np.array([1, 2], dtype=dtype),
          expected=np.array([4, 3], dtype=dtype))
      self._testBinary(
          math_ops.subtract,
          np.array([[7], [10]], dtype=dtype),
          dtype(7),
          expected=np.array([[0], [3]], dtype=dtype))

      # min/max not supported for complex
      if dtype not in self.complex_types | {np.uint8, np.int8}:
        self._testBinary(
            math_ops.maximum,
            np.array([1, 2], dtype=dtype),
            np.array([10, 20], dtype=dtype),
            expected=np.array([10, 20], dtype=dtype))
        self._testBinary(
            math_ops.maximum,
            dtype(5),
            np.array([1, 20], dtype=dtype),
            expected=np.array([5, 20], dtype=dtype))
        self._testBinary(
            math_ops.maximum,
            np.array([[10], [2]], dtype=dtype),
            dtype(7),
            expected=np.array([[10], [7]], dtype=dtype))

        self._testBinary(
            math_ops.minimum,
            np.array([1, 20], dtype=dtype),
            np.array([10, 2], dtype=dtype),
            expected=np.array([1, 2], dtype=dtype))
        self._testBinary(
            math_ops.minimum,
            dtype(5),
            np.array([1, 20], dtype=dtype),
            expected=np.array([1, 5], dtype=dtype))
        self._testBinary(
            math_ops.minimum,
            np.array([[10], [2]], dtype=dtype),
            dtype(7),
            expected=np.array([[7], [2]], dtype=dtype))

      # Complex support for squared_difference is incidental, see b/68205550
      if dtype not in self.complex_types | {np.uint8, np.int8}:
        self._testBinary(
            math_ops.squared_difference,
            np.array([1, 2], dtype=dtype),
            np.array([10, 20], dtype=dtype),
            expected=np.array([81, 324], dtype=dtype))
        self._testBinary(
            math_ops.squared_difference,
            dtype(5),
            np.array([1, 2], dtype=dtype),
            expected=np.array([16, 9], dtype=dtype))
        self._testBinary(
            math_ops.squared_difference,
            np.array([[1], [2]], dtype=dtype),
            dtype(7),
            expected=np.array([[36], [25]], dtype=dtype))

      self._testBinary(
          nn_ops.bias_add,
          np.array([[1, 2], [3, 4]], dtype=dtype),
          np.array([2, 0], dtype=dtype),
          expected=np.array([[3, 2], [5, 4]], dtype=dtype))
      self._testBinary(
          nn_ops.bias_add,
          np.array([[[[1, 2], [3, 4]]]], dtype=dtype),
          np.array([2, 0], dtype=dtype),
          expected=np.array([[[[3, 2], [5, 4]]]], dtype=dtype))

    if np.int64 in self.numeric_types:
      self._testBinary(
          math_ops.add,
          np.array([0xffffffff, 0xfffffffff, 1, 1], dtype=np.int64),
          np.array([1, 1, 0xffffffff, 0xfffffffff], dtype=np.int64),
          expected=np.array([1 << 32, 1 << 36, 1 << 32, 1 << 36],
                            dtype=np.int64))

  def testNextAfter(self):
    for dtype in self.numeric_types:
      if dtype in [np.float32, np.float64]:
        x = np.array([
            -0.0, 0.0, -0.0, +0.0, np.inf, np.inf, -np.inf, -np.inf, 2.0, 2.0,
            1.0
        ],
                     dtype=dtype)
        y = np.array(
            [-0.0, 0.0, +0.0, -0.0, 1.0, -1.0, 1.0, -1.0, 2.0, 1.0, 2.0],
            dtype=dtype)
        expected = np.nextafter(x, y)

        # We use assertAllEqual to expose any bugs hidden by relative or
        # absolute error tolerances.
        def NextAfterEqualityTest(result, expected, rtol, atol):
          del rtol
          del atol
          return self.assertAllEqual(result, expected)

        self._testBinary(
            math_ops.nextafter,
            x,
            y,
            expected=expected,
            equality_test=NextAfterEqualityTest)

  def testComplexOps(self):
    for dtype in self.complex_types:
      ctypes = {np.complex64: np.float32, np.complex128: np.float64}
      self._testBinary(
          math_ops.complex,
          np.array([[[[-1, 2], [2, 0]]]], dtype=ctypes[dtype]),
          np.array([[[[2, -3], [0, 4]]]], dtype=ctypes[dtype]),
          expected=np.array([[[[-1 + 2j, 2 - 3j], [2, 4j]]]], dtype=dtype))

      self._testBinary(
          lambda x, y: math_ops.approximate_equal(x, y, tolerance=0.0001),
          np.array([[[[-1 + 2j, 2.00009999 - 3j], [2 - 3j, 3 + 4.01j]]]],
                   dtype=dtype),
          np.array([[[[-1.001 + 2j, 2 - 3j], [2 - 3.00009j, 3 + 4j]]]],
                   dtype=dtype),
          expected=np.array([[[[False, True], [True, False]]]], dtype=dtype))

      self._testBinary(
          gen_math_ops.real_div,
          np.array(
              [3, 3j, -1.5j, -8, 2 + 3j, 2 + 4j, 9.663546088957395e-28 + 0j],
              dtype=dtype),
          np.array([
              2, -2, 7j, -4j, 4 - 6j, 1 + 2j,
              9.39511792677288e-16 - 1.529841108938729e-23j
          ],
                   dtype=dtype),
          expected=np.array([
              1.5, -1.5j, -0.2142857, -2j,
              (2 + 3j) / (4 - 6j), 2, 1.028571e-12 + 1.674859e-20j
          ],
                            dtype=dtype))

      self._testBinary(
          math_ops.pow,
          dtype(3 + 2j),
          dtype(4 - 5j),
          expected=np.power(dtype(3 + 2j), dtype(4 - 5j)))
      self._testBinary(  # empty rhs
          math_ops.pow,
          np.array([1 + 2j, 2 - 3j], dtype=dtype),
          np.zeros(shape=[0, 2], dtype=dtype),
          expected=np.zeros(shape=[0, 2], dtype=dtype))
      self._testBinary(  # to zero power
          math_ops.pow,
          np.array([1 + 2j, 2 - 3j], dtype=dtype),
          np.zeros(shape=[1, 2], dtype=dtype),
          expected=np.ones(shape=[1, 2], dtype=dtype))
      lhs = np.array([1 - 2j, 4 + 3j, 2 - 3j, 3, 2j, 1, 4], dtype=dtype)
      rhs = np.array([2, 3j, 3 + 4j, 2 + 3j, 3 - 2j, 2, 3 + 3j], dtype=dtype)
      scalar = dtype(2 + 2j)
      self._testBinary(math_ops.pow, lhs, rhs, expected=np.power(lhs, rhs))
      self._testBinary(
          math_ops.pow, scalar, rhs, expected=np.power(scalar, rhs))
      self._testBinary(math_ops.pow, lhs, scalar, np.power(lhs, scalar))

      lhs = np.array([4 + 2j, -3 - 1j, 2j, 1], dtype=dtype)
      rhs = np.array([5, -6j, 7 - 3j, -8j], dtype=dtype)
      self._testBinary(
          gen_math_ops.reciprocal_grad, lhs, rhs, expected=-rhs * lhs * lhs)

      self._testBinary(
          gen_math_ops.sigmoid_grad, lhs, rhs, expected=rhs * lhs * (1 - lhs))

      self._testBinary(
          gen_math_ops.rsqrt_grad, lhs, rhs, expected=lhs**3 * rhs / -2)

      self._testBinary(
          gen_math_ops.sqrt_grad, lhs, rhs, expected=rhs / (2 * lhs))

      self._testBinary(
          gen_math_ops.tanh_grad, lhs, rhs, expected=rhs * (1 - lhs * lhs))

  def testComplexMath(self):
    for dtype in self.complex_types:
      self._testBinary(
          math_ops.add,
          np.array([1 + 3j, 2 + 7j], dtype=dtype),
          np.array([10 - 4j, 20 + 17j], dtype=dtype),
          expected=np.array([11 - 1j, 22 + 24j], dtype=dtype))
      self._testBinary(
          math_ops.add,
          dtype(5 - 7j),
          np.array([1 + 2j, 2 + 4j], dtype=dtype),
          expected=np.array([6 - 5j, 7 - 3j], dtype=dtype))
      self._testBinary(
          math_ops.add,
          np.array([[1 - 2j], [2 + 1j]], dtype=dtype),
          dtype(7 + 5j),
          expected=np.array([[8 + 3j], [9 + 6j]], dtype=dtype))

      self._testBinary(
          math_ops.subtract,
          np.array([1 + 3j, 2 + 7j], dtype=dtype),
          np.array([10 - 4j, 20 + 17j], dtype=dtype),
          expected=np.array([-9 + 7j, -18 - 10j], dtype=dtype))
      self._testBinary(
          math_ops.subtract,
          dtype(5 - 7j),
          np.array([1 + 2j, 2 + 4j], dtype=dtype),
          expected=np.array([4 - 9j, 3 - 11j], dtype=dtype))
      self._testBinary(
          math_ops.subtract,
          np.array([[1 - 2j], [2 + 1j]], dtype=dtype),
          dtype(7 + 5j),
          expected=np.array([[-6 - 7j], [-5 - 4j]], dtype=dtype))

      self._testBinary(
          math_ops.multiply,
          np.array([1 + 3j, 2 + 7j], dtype=dtype),
          np.array([10 - 4j, 20 + 17j], dtype=dtype),
          expected=np.array([(1 + 3j) * (10 - 4j), (2 + 7j) * (20 + 17j)],
                            dtype=dtype))
      self._testBinary(
          math_ops.multiply,
          dtype(5 - 7j),
          np.array([1 + 2j, 2 + 4j], dtype=dtype),
          expected=np.array([(5 - 7j) * (1 + 2j), (5 - 7j) * (2 + 4j)],
                            dtype=dtype))
      self._testBinary(
          math_ops.multiply,
          np.array([[1 - 2j], [2 + 1j]], dtype=dtype),
          dtype(7 + 5j),
          expected=np.array([[(7 + 5j) * (1 - 2j)], [(7 + 5j) * (2 + 1j)]],
                            dtype=dtype))

      self._testBinary(
          math_ops.div,
          np.array([8 - 1j, 2 + 16j], dtype=dtype),
          np.array([2 + 4j, 4 - 8j], dtype=dtype),
          expected=np.array([(8 - 1j) / (2 + 4j), (2 + 16j) / (4 - 8j)],
                            dtype=dtype))
      self._testBinary(
          math_ops.div,
          dtype(1 + 2j),
          np.array([2 + 4j, 4 - 8j], dtype=dtype),
          expected=np.array([(1 + 2j) / (2 + 4j), (1 + 2j) / (4 - 8j)],
                            dtype=dtype))
      self._testBinary(
          math_ops.div,
          np.array([2 + 4j, 4 - 8j], dtype=dtype),
          dtype(1 + 2j),
          expected=np.array([(2 + 4j) / (1 + 2j), (4 - 8j) / (1 + 2j)],
                            dtype=dtype))

      # TODO(b/68205550): math_ops.squared_difference shouldn't be supported.

      self._testBinary(
          nn_ops.bias_add,
          np.array([[1 + 2j, 2 + 7j], [3 - 5j, 4 + 2j]], dtype=dtype),
          np.array([2 + 6j, -1 - 3j], dtype=dtype),
          expected=np.array([[3 + 8j, 1 + 4j], [5 + 1j, 3 - 1j]], dtype=dtype))
      self._testBinary(
          nn_ops.bias_add,
          np.array([[[[1 + 4j, 2 - 1j], [3 + 7j, 4]]]], dtype=dtype),
          np.array([2 + 1j, -1 + 2j], dtype=dtype),
          expected=np.array([[[[3 + 5j, 1 + 1j], [5 + 8j, 3 + 2j]]]],
                            dtype=dtype))

  def _testDivision(self, dtype):
    """Test cases for division operators."""
    self._testBinary(
        math_ops.div,
        np.array([10, 20], dtype=dtype),
        np.array([10, 2], dtype=dtype),
        expected=np.array([1, 10], dtype=dtype))
    self._testBinary(
        math_ops.div,
        dtype(40),
        np.array([2, 20], dtype=dtype),
        expected=np.array([20, 2], dtype=dtype))
    self._testBinary(
        math_ops.div,
        np.array([[10], [4]], dtype=dtype),
        dtype(2),
        expected=np.array([[5], [2]], dtype=dtype))

    if dtype in [np.float32, np.float64]:
      nums = np.arange(-10, 10, .25, dtype=dtype).reshape(80, 1)
      divs = np.arange(-3, 3, .25, dtype=dtype).reshape(1, 24)
      np_result = np.true_divide(nums, divs)
      np_result[:, divs[0] == 0] = 0
      self._testBinary(
          gen_math_ops.div_no_nan,
          nums,
          divs,
          expected=np_result,
          rtol=7e-15 if dtype == np.float64 else None,
          atol=3.9e-15 if dtype == np.float64 else None)

    # floordiv/truncatediv unsupported for complex.
    if dtype not in self.complex_types:
      self._testBinary(
          gen_math_ops.floor_div,
          np.array([3, 3, -1, -9, -8], dtype=dtype),
          np.array([2, -2, 7, 2, -4], dtype=dtype),
          expected=np.array([1, -2, -1, -5, 2], dtype=dtype))

      self._testBinary(
          gen_math_ops.truncate_div,
          np.array([3, 3, -1, -9, -8.1], dtype=dtype),
          np.array([2, -2, 7, 2, -4], dtype=dtype),
          expected=np.array([1, -1, 0, -4, 2], dtype=dtype))

    if dtype in self.signed_int_types:
      # Overflow cases.
      int_min = np.iinfo(dtype).min
      int_max = np.iinfo(dtype).max
      self._testBinary(
          gen_math_ops.floor_div,
          np.array([int_min, -1, 1, int_max], dtype=dtype).reshape([1, 4]),
          np.array([int_min, -1, 1, int_max], dtype=dtype).reshape([4, 1]),
          expected=np.array([[1, 0, -1, -1], [int_min, 1, -1, -1 * int_max],
                             [int_min, -1, 1, int_max], [-2, -1, 0, 1]],
                            dtype=dtype))

  def testIntDivision(self):
    for dtype in self.signed_int_types:
      self._testDivision(dtype)

  def testFloatDivision(self):
    for dtype in self.float_types | self.complex_types:
      self._testDivision(dtype)

  def _testRemainder(self, dtype):
    """Test cases for remainder operators."""
    self._testBinary(
        gen_math_ops.floor_mod,
        np.array([3, 3, -1, -8], dtype=dtype),
        np.array([2, -2, 7, -4], dtype=dtype),
        expected=np.array([1, -1, 6, 0], dtype=dtype))
    self._testBinary(
        gen_math_ops.truncate_mod,
        np.array([3, 3, -1, -8], dtype=dtype),
        np.array([2, -2, 7, -4], dtype=dtype),
        expected=np.array([1, 1, -1, 0], dtype=dtype))
    if dtype in self.signed_int_types:
      # Overflow cases.
      int_min = np.iinfo(dtype).min
      int_max = np.iinfo(dtype).max
      self._testBinary(
          gen_math_ops.floor_mod,
          np.array([int_min, -1, 1, int_max], dtype=dtype).reshape([1, 4]),
          np.array([int_min, -1, 1, int_max], dtype=dtype).reshape([4, 1]),
          expected=np.array([[0, -1, -1 * int_max, -1], [0, 0, 0, 0],
                             [0, 0, 0, 0], [int_max - 1, int_max - 1, 1, 0]],
                            dtype=dtype))
      self._testBinary(
          gen_math_ops.truncate_mod,
          np.array([int_min, -1, 1, int_max], dtype=dtype).reshape([1, 4]),
          np.array([int_min, -1, 1, int_max], dtype=dtype).reshape([4, 1]),
          expected=np.array(
              [[0, -1, 1, int_max], [0, 0, 0, 0], [0, 0, 0, 0], [-1, -1, 1, 0]],
              dtype=dtype))

  def testIntRemainder(self):
    for dtype in self.signed_int_types - {np.int8}:
      self._testRemainder(dtype)

  def testFloatRemainder(self):
    for dtype in self.float_types:
      self._testRemainder(dtype)

  def testLogicalOps(self):
    self._testBinary(
        math_ops.logical_and,
        np.array([[True, False], [False, True]], dtype=np.bool_),
        np.array([[False, True], [False, True]], dtype=np.bool_),
        expected=np.array([[False, False], [False, True]], dtype=np.bool_))

    self._testBinary(
        math_ops.logical_or,
        np.array([[True, False], [False, True]], dtype=np.bool_),
        np.array([[False, True], [False, True]], dtype=np.bool_),
        expected=np.array([[True, True], [False, True]], dtype=np.bool_))

  def testComparisons(self):
    self._testBinary(
        math_ops.equal,
        np.array([1, 5, 20], dtype=np.float32),
        np.array([10, 5, 2], dtype=np.float32),
        expected=np.array([False, True, False], dtype=np.bool_))
    self._testBinary(
        math_ops.equal,
        np.float32(5),
        np.array([1, 5, 20], dtype=np.float32),
        expected=np.array([False, True, False], dtype=np.bool_))
    self._testBinary(
        math_ops.equal,
        np.array([[10], [7], [2]], dtype=np.float32),
        np.float32(7),
        expected=np.array([[False], [True], [False]], dtype=np.bool_))

    self._testBinary(
        math_ops.not_equal,
        np.array([1, 5, 20], dtype=np.float32),
        np.array([10, 5, 2], dtype=np.float32),
        expected=np.array([True, False, True], dtype=np.bool_))
    self._testBinary(
        math_ops.not_equal,
        np.float32(5),
        np.array([1, 5, 20], dtype=np.float32),
        expected=np.array([True, False, True], dtype=np.bool_))
    self._testBinary(
        math_ops.not_equal,
        np.array([[10], [7], [2]], dtype=np.float32),
        np.float32(7),
        expected=np.array([[True], [False], [True]], dtype=np.bool_))

    for greater_op in [math_ops.greater, (lambda x, y: x > y)]:
      self._testBinary(
          greater_op,
          np.array([1, 5, 20], dtype=np.float32),
          np.array([10, 5, 2], dtype=np.float32),
          expected=np.array([False, False, True], dtype=np.bool_))
      self._testBinary(
          greater_op,
          np.float32(5),
          np.array([1, 5, 20], dtype=np.float32),
          expected=np.array([True, False, False], dtype=np.bool_))
      self._testBinary(
          greater_op,
          np.array([[10], [7], [2]], dtype=np.float32),
          np.float32(7),
          expected=np.array([[True], [False], [False]], dtype=np.bool_))

    for greater_equal_op in [math_ops.greater_equal, (lambda x, y: x >= y)]:
      self._testBinary(
          greater_equal_op,
          np.array([1, 5, 20], dtype=np.float32),
          np.array([10, 5, 2], dtype=np.float32),
          expected=np.array([False, True, True], dtype=np.bool_))
      self._testBinary(
          greater_equal_op,
          np.float32(5),
          np.array([1, 5, 20], dtype=np.float32),
          expected=np.array([True, True, False], dtype=np.bool_))
      self._testBinary(
          greater_equal_op,
          np.array([[10], [7], [2]], dtype=np.float32),
          np.float32(7),
          expected=np.array([[True], [True], [False]], dtype=np.bool_))

    for less_op in [math_ops.less, (lambda x, y: x < y)]:
      self._testBinary(
          less_op,
          np.array([1, 5, 20], dtype=np.float32),
          np.array([10, 5, 2], dtype=np.float32),
          expected=np.array([True, False, False], dtype=np.bool_))
      self._testBinary(
          less_op,
          np.float32(5),
          np.array([1, 5, 20], dtype=np.float32),
          expected=np.array([False, False, True], dtype=np.bool_))
      self._testBinary(
          less_op,
          np.array([[10], [7], [2]], dtype=np.float32),
          np.float32(7),
          expected=np.array([[False], [False], [True]], dtype=np.bool_))
      if np.int64 in self.numeric_types:
        self._testBinary(
            less_op,
            np.array([[10], [7], [2], [-1]], dtype=np.int64),
            np.int64(7),
            expected=np.array([[False], [False], [True], [True]],
                              dtype=np.bool_))

    for less_equal_op in [math_ops.less_equal, (lambda x, y: x <= y)]:
      self._testBinary(
          less_equal_op,
          np.array([1, 5, 20], dtype=np.float32),
          np.array([10, 5, 2], dtype=np.float32),
          expected=np.array([True, True, False], dtype=np.bool_))
      self._testBinary(
          less_equal_op,
          np.float32(5),
          np.array([1, 5, 20], dtype=np.float32),
          expected=np.array([False, True, True], dtype=np.bool_))
      self._testBinary(
          less_equal_op,
          np.array([[10], [7], [2]], dtype=np.float32),
          np.float32(7),
          expected=np.array([[False], [True], [True]], dtype=np.bool_))

  def testS64Comparisons(self):
    for op in [(lambda x, y: x < y), (lambda x, y: x <= y),
               (lambda x, y: x >= y), (lambda x, y: x > y)]:
      lhs = np.array([
          np.int64(0x000000007FFFFFFF),
          np.int64(0x000000007FFFFFFF),
          np.int64(0x0000000080000000),
          np.int64(0x0000000080000000),
          np.int64(0x0000000080000001),
          np.int64(0x00000000FFFF0000),
          np.int64(0x00000000FFFF0000),
          np.int64(0x00000000FFFFFFFE),
          np.int64(0x00000000FFFFFFFF),
          np.int64(0x00000000FFFFFFFF),
          np.int64(0x0000000100000000),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000002),
          np.int64(-0x7FFFFFFF00000002),
          np.int64(-0x7FFFFFFF00000002),
          np.int64(-0x7FFFFFFF00000001),
          np.int64(-0x7FFFFFFF00000001),
          np.int64(-0x7FFFFFFF00000001),
          np.int64(-0x7FFFFFFF00000001),
          np.int64(0x7ffffffefff00010),
          np.int64(0x7ffffffefff00010),
          np.int64(-1),
          np.int64(-1)
      ],
                     dtype=np.int64)
      rhs = np.array([
          np.int64(0x000000007FFFFFFE),
          np.int64(0x000000007FFFFFFF),
          np.int64(0x000000007FFFFFFF),
          np.int64(0x0000000080000000),
          np.int64(0x0000000080000001),
          np.int64(0x00000000FFFF0000),
          np.int64(0x00000000FFFF0001),
          np.int64(0x00000000FFFFFFFF),
          np.int64(0x00000000FFFFFFFE),
          np.int64(0x00000000FFFFFFFF),
          np.int64(0x00000000FFFFFFFF),
          np.int64(0x0000000100000001),
          np.int64(0x0000000100000002),
          np.int64(0x0000000100000003),
          np.int64(0x0000000200000001),
          np.int64(0x0000000200000002),
          np.int64(0x0000000200000003),
          np.int64(0x0000000300000001),
          np.int64(0x0000000300000002),
          np.int64(0x0000000300000003),
          np.int64(0x00000000FFFFFFFF),
          np.int64(-0x7FFFFFFF00000001),
          np.int64(0x00000000FFFFFFFE),
          np.int64(0x00000000FFFFFFFF),
          np.int64(-0x7FFFFFFF00000002),
          np.int64(-0x7FFFFFFF00000001),
          np.int64(0x00000000FFFFFFFF),
          np.int64(-0x7FFFFFFF00000001),
          np.int64(-2),
          np.int64(-1)
      ],
                     dtype=np.int64)
      expected = np.array([op(l, r) for l, r in zip(lhs, rhs)], dtype=np.bool_)
      self._testBinary(op, lhs, rhs, expected=expected)

  def testBroadcasting(self):
    """Tests broadcasting behavior of an operator."""

    for dtype in self.numeric_types:
      self._testBinary(
          math_ops.add,
          np.array(3, dtype=dtype),
          np.array([10, 20], dtype=dtype),
          expected=np.array([13, 23], dtype=dtype))
      self._testBinary(
          math_ops.add,
          np.array([10, 20], dtype=dtype),
          np.array(4, dtype=dtype),
          expected=np.array([14, 24], dtype=dtype))

      # [1,3] x [4,1] => [4,3]
      self._testBinary(
          math_ops.add,
          np.array([[10, 20, 30]], dtype=dtype),
          np.array([[1], [2], [3], [4]], dtype=dtype),
          expected=np.array(
              [[11, 21, 31], [12, 22, 32], [13, 23, 33], [14, 24, 34]],
              dtype=dtype))

      # [3] * [4,1] => [4,3]
      self._testBinary(
          math_ops.add,
          np.array([10, 20, 30], dtype=dtype),
          np.array([[1], [2], [3], [4]], dtype=dtype),
          expected=np.array(
              [[11, 21, 31], [12, 22, 32], [13, 23, 33], [14, 24, 34]],
              dtype=dtype))

  def testFill(self):
    for dtype in self.numeric_types:
      self._testBinary(
          array_ops.fill,
          np.array([], dtype=np.int32),
          dtype(42),
          expected=dtype(42))
      self._testBinary(
          array_ops.fill,
          np.array([1, 2], dtype=np.int32),
          dtype(7),
          expected=np.array([[7, 7]], dtype=dtype))
      self._testBinary(
          array_ops.fill,
          np.array([3, 2], dtype=np.int32),
          dtype(50),
          expected=np.array([[50, 50], [50, 50], [50, 50]], dtype=dtype))

  # Helper method used by testMatMul, testSparseMatMul below.
  def _testMatMul(self, op, test_dtypes):
    for dtype in test_dtypes:
      self._testBinary(
          op,
          np.array([[-0.25]], dtype=dtype),
          np.array([[8]], dtype=dtype),
          expected=np.array([[-2]], dtype=dtype))
      self._testBinary(
          op,
          np.array([[100, 10, 0.5]], dtype=dtype),
          np.array([[1, 3], [2, 5], [6, 8]], dtype=dtype),
          expected=np.array([[123, 354]], dtype=dtype))
      self._testBinary(
          op,
          np.array([[1, 3], [2, 5], [6, 8]], dtype=dtype),
          np.array([[100], [10]], dtype=dtype),
          expected=np.array([[130], [250], [680]], dtype=dtype))
      self._testBinary(
          op,
          np.array([[1000, 100], [10, 1]], dtype=dtype),
          np.array([[1, 2], [3, 4]], dtype=dtype),
          expected=np.array([[1300, 2400], [13, 24]], dtype=dtype))

      self._testBinary(
          op,
          np.array([], dtype=dtype).reshape((2, 0)),
          np.array([], dtype=dtype).reshape((0, 3)),
          expected=np.array([[0, 0, 0], [0, 0, 0]], dtype=dtype))

  def testMatMul(self):
    self._testMatMul(math_ops.matmul, self.float_types | {np.float64})

    for dtype in self.float_types | {np.float64}:
      self._testBinary(
          math_ops.matmul,
          np.array([[3.1415926535897932]], dtype=dtype),
          np.array([[2.7182818284590452]], dtype=dtype),
          expected=np.array([[8.5397342226735668]], dtype=dtype),
          rtol=1e-14)

      # Edge case with a large range of exponent. Not supported by float16.
      if dtype != np.float16:
        self._testBinary(
            math_ops.matmul,
            np.array([[9.4039548065783000e-38]], dtype=dtype),
            np.array([[4.5070591730234615e37]], dtype=dtype),
            expected=np.array([[4.2384180773686798]], dtype=dtype),
            rtol=1e-14)

  def testSparseMatMul(self):
    # Binary wrappers for sparse_matmul with different hints
    def SparseMatmulWrapperTF(a, b):
      return math_ops.sparse_matmul(a, b, a_is_sparse=True)

    def SparseMatmulWrapperFT(a, b):
      return math_ops.sparse_matmul(a, b, b_is_sparse=True)

    def SparseMatmulWrapperTT(a, b):
      return math_ops.sparse_matmul(a, b, a_is_sparse=True, b_is_sparse=True)

    # TODO(b/314165739): SparseMatmul XlaBuilder lowering does not support
    # float16 and float64.
    float_types = self.float_types - {np.float16, np.float64}
    self._testMatMul(math_ops.sparse_matmul, float_types)
    self._testMatMul(SparseMatmulWrapperTF, float_types)
    self._testMatMul(SparseMatmulWrapperFT, float_types)
    self._testMatMul(SparseMatmulWrapperTT, float_types)

  def testBatchMatMul(self):
    # Tests with batches of matrices.
    for dtype in self.float_types | {np.float64}:
      self._testBinary(
          math_ops.matmul,
          np.array([[[-0.25]]], dtype=dtype),
          np.array([[[8]]], dtype=dtype),
          expected=np.array([[[-2]]], dtype=dtype))
      self._testBinary(
          math_ops.matmul,
          np.array([[[-0.25]], [[4]]], dtype=dtype),
          np.array([[[8]], [[2]]], dtype=dtype),
          expected=np.array([[[-2]], [[8]]], dtype=dtype))
      self._testBinary(
          math_ops.matmul,
          np.array([[[[7, 13], [10, 1]], [[2, 0.25], [20, 2]]],
                    [[[3, 5], [30, 3]], [[0.75, 1], [40, 4]]]],
                   dtype=dtype),
          np.array([[[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
                    [[[11, 22], [33, 44]], [[55, 66], [77, 88]]]],
                   dtype=dtype),
          expected=np.array(
              [[[[46, 66], [13, 24]], [[11.75, 14], [114, 136]]],
               [[[198, 286], [429, 792]], [[118.25, 137.5], [2508, 2992]]]],
              dtype=dtype))

      self._testBinary(
          math_ops.matmul,
          np.array([], dtype=dtype).reshape((2, 2, 0)),
          np.array([], dtype=dtype).reshape((2, 0, 3)),
          expected=np.array([[[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 0]]],
                            dtype=dtype))
      self._testBinary(
          math_ops.matmul,
          np.array([], dtype=dtype).reshape((0, 2, 4)),
          np.array([], dtype=dtype).reshape((0, 4, 3)),
          expected=np.array([], dtype=dtype).reshape(0, 2, 3))  # pylint: disable=too-many-function-args

      # Regression test for b/31472796.
      if dtype != np.float16 and hasattr(np, "matmul"):
        x = np.arange(0, 3 * 5 * 2 * 7, dtype=dtype).reshape((3, 5, 2, 7))
        self._testBinary(
            lambda x, y: math_ops.matmul(x, y, adjoint_b=True),
            x,
            x,
            expected=np.matmul(x, x.transpose([0, 1, 3, 2])))

  def testBatchMatMulMixedPrecision(self):
    # Verify that accumulation happens in the specified output type int32 by
    # using a result (16 * 16 * 16) that doesn't fit in int8.
    self._testBinary(
        lambda x, y: math_ops.matmul(x, y, output_type=np.int32),
        np.tile(np.array([[[16]]], dtype=np.int8), (1, 1, 16)),
        np.tile(np.array([[[16]]], dtype=np.int8), (1, 16, 1)),
        expected=np.array([[[16 * 16 * 16]]], dtype=np.int32))

  def testExpandDims(self):
    for dtype in self.numeric_types:
      self._testBinary(
          array_ops.expand_dims,
          dtype(7),
          np.int32(0),
          expected=np.array([7], dtype=dtype))
      self._testBinary(
          array_ops.expand_dims,
          np.array([42], dtype=dtype),
          np.array([0], dtype=np.int64),
          expected=np.array([[42]], dtype=dtype))
      self._testBinary(
          array_ops.expand_dims,
          np.array([], dtype=dtype),
          np.int32(0),
          expected=np.array([[]], dtype=dtype))
      self._testBinary(
          array_ops.expand_dims,
          np.array([[[1, 2], [3, 4]]], dtype=dtype),
          np.int32(0),
          expected=np.array([[[[1, 2], [3, 4]]]], dtype=dtype))
      self._testBinary(
          array_ops.expand_dims,
          np.array([[[1, 2], [3, 4]]], dtype=dtype),
          np.int32(1),
          expected=np.array([[[[1, 2], [3, 4]]]], dtype=dtype))
      self._testBinary(
          array_ops.expand_dims,
          np.array([[[1, 2], [3, 4]]], dtype=dtype),
          np.int32(2),
          expected=np.array([[[[1, 2]], [[3, 4]]]], dtype=dtype))
      self._testBinary(
          array_ops.expand_dims,
          np.array([[[1, 2], [3, 4]]], dtype=dtype),
          np.int32(3),
          expected=np.array([[[[1], [2]], [[3], [4]]]], dtype=dtype))
      self._testBinary(
          array_ops.expand_dims,
          np.array([[[1, 2], [3, 4]]], dtype=dtype),
          np.array([2], dtype=np.int64),
          expected=np.array([[[[1, 2]], [[3, 4]]]], dtype=dtype))

  def testBatchMatMulBroadcast(self):
    """Tests broadcasting behavior of BatchMatMul."""
    # [2, 3] @ [1, 3, 4] -> [1, 2, 4]
    self._testBinary(
        math_ops.matmul,
        np.array([[10, 20, 30], [11, 21, 31]], dtype=np.float32),
        np.array([[[1, 2, 3, 4], [2, 4, 6, 8], [3, 6, 9, 12]]],
                 dtype=np.float32),
        expected=np.array([[[140, 280, 420, 560], [146, 292, 438, 584]]],
                          dtype=np.float32))
    # [1, 2, 3] @ [3, 4] -> [1, 2, 4]
    self._testBinary(
        math_ops.matmul,
        np.array([[[10, 20, 30], [11, 21, 31]]], dtype=np.float32),
        np.array([[1, 2, 3, 4], [2, 4, 6, 8], [3, 6, 9, 12]], dtype=np.float32),
        expected=np.array([[[140, 280, 420, 560], [146, 292, 438, 584]]],
                          dtype=np.float32))
    # [2, 1, 3] @ [3, 1] -> [2, 1, 1]
    self._testBinary(
        math_ops.matmul,
        np.array([[[10, 20, 30]], [[11, 21, 31]]], dtype=np.float32),
        np.array([[1], [2], [3]], dtype=np.float32),
        expected=np.array([[[140]], [[146]]], dtype=np.float32))
    # [2, 1, 3] @ [1, 3] -> [2, 1, 1] (adjoint_b)
    self._testBinary(
        lambda x, y: math_ops.matmul(x, y, adjoint_b=True),
        np.array([[[10, 20, 30]], [[11, 21, 31]]], dtype=np.float32),
        np.array([[1, 2, 3]], dtype=np.float32),
        expected=np.array([[[140]], [[146]]], dtype=np.float32))
    # [2, 3, 1] @ [3, 1] -> [2, 1, 1] (adjoint_a)
    self._testBinary(
        lambda x, y: math_ops.matmul(x, y, adjoint_a=True),
        np.array([[[10], [20], [30]], [[11], [21], [31]]], dtype=np.float32),
        np.array([[1], [2], [3]], dtype=np.float32),
        expected=np.array([[[140]], [[146]]], dtype=np.float32))
    # [2, 3, 1] @ [1, 3] -> [2, 1, 1] (adjoint_a and adjoint_b)
    self._testBinary(
        lambda x, y: math_ops.matmul(x, y, adjoint_a=True, adjoint_b=True),
        np.array([[[10], [20], [30]], [[11], [21], [31]]], dtype=np.float32),
        np.array([[1, 2, 3]], dtype=np.float32),
        expected=np.array([[[140]], [[146]]], dtype=np.float32))
    # [5, 1, 2, 3] @ [1, 7, 3, 4] -> [5, 7, 2, 4]
    self._testBinary(
        math_ops.matmul,
        np.ones([5, 1, 2, 3], dtype=np.float32),
        np.ones([1, 7, 3, 4], dtype=np.float32),
        expected=np.full([5, 7, 2, 4], 3, dtype=np.float32))
    # [4, 5, 1, 2, 3] @ [1, 1, 3, 5] -> [4, 5, 1, 2, 5]
    self._testBinary(
        math_ops.matmul,
        np.full([4, 5, 1, 2, 3], 2., dtype=np.float32),
        np.full([1, 1, 3, 5], 3., dtype=np.float32),
        expected=np.full([4, 5, 1, 2, 5], 18., dtype=np.float32))

  def testBatchMatMulRejectsMismatchedInnerDimensions(self):
    # xla::BatchDot broadcasts an inner dimension of size 1, but TensorFlow's
    # BatchMatMul requires the inner dimensions to match. With unknown shapes,
    # shape inference doesn't reject them first, and matmul emits
    # BatchMatMulV2.
    for x_shape, y_shape, adjoint_a, adjoint_b in (
        ([1, 4], [1, 1], False, False),
        ([2, 3, 4], [2, 1, 5], False, False),
        ([4, 1], [1, 1], True, False),
        ([1, 4], [4, 1], False, True),
        ([4, 1], [4, 1], True, True),
    ):
      with self.subTest(
          x_shape=x_shape,
          y_shape=y_shape,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b,
      ), self.session():
        with self.test_scope():
          x = array_ops.placeholder(dtypes.float32)
          y = array_ops.placeholder(dtypes.float32)
          output = math_ops.matmul(
              x, y, adjoint_a=adjoint_a, adjoint_b=adjoint_b
          )
        with self.assertRaisesRegex(
            errors.InvalidArgumentError, "Matrix size-incompatible"
        ):
          output.eval({
              x: np.ones(x_shape, dtype=np.float32),
              y: np.ones(y_shape, dtype=np.float32),
          })

  def testBatchMatMulAcceptsMatchingInnerDimensions(self):
    # The checks must let valid operands of unknown shape through, including
    # ones whose batch dimensions broadcast.
    for x_shape, y_shape, adjoint_a, adjoint_b, out_shape in (
        ([2, 3, 4], [4, 5], False, False, [2, 3, 5]),
        ([2, 4, 3], [4, 5], True, False, [2, 3, 5]),
        ([2, 3, 4], [5, 4], False, True, [2, 3, 5]),
        ([2, 4, 3], [5, 4], True, True, [2, 3, 5]),
    ):
      with self.subTest(
          x_shape=x_shape,
          y_shape=y_shape,
          adjoint_a=adjoint_a,
          adjoint_b=adjoint_b,
      ), self.session() as sess:
        with self.test_scope():
          x = array_ops.placeholder(dtypes.float32)
          y = array_ops.placeholder(dtypes.float32)
          output = math_ops.matmul(
              x, y, adjoint_a=adjoint_a, adjoint_b=adjoint_b
          )
        result = sess.run(
            output,
            {
                x: np.ones(x_shape, dtype=np.float32),
                y: np.ones(y_shape, dtype=np.float32),
            },
        )
        self.assertAllEqual(np.full(out_shape, 4.0, dtype=np.float32), result)

  def testBatchMatMulV1AndV3RejectMismatchedInnerDimensions(self):
    # BatchMatMul and BatchMatMulV3 share the XLA kernel with BatchMatMulV2.
    for name, op in (
        ("BatchMatMul", gen_math_ops.batch_mat_mul),
        (
            "BatchMatMulV3",
            lambda x, y: gen_math_ops.batch_mat_mul_v3(
                x, y, Tout=dtypes.float32
            ),
        ),
    ):
      with self.subTest(op=name), self.session():
        with self.test_scope():
          x = array_ops.placeholder(dtypes.float32)
          y = array_ops.placeholder(dtypes.float32)
          output = op(x, y)
        with self.assertRaisesRegex(
            errors.InvalidArgumentError, "Matrix size-incompatible"
        ):
          output.eval({
              x: np.ones([1, 4], dtype=np.float32),
              y: np.ones([1, 1], dtype=np.float32),
          })

  def testBatchMatMulRejectsRankBelowTwo(self):
    # With unknown shapes, shape inference can't reject rank-1 operands, so
    # the XLA kernel has to.
    for x_shape, y_shape in (([4], [4, 1]), ([1, 4], [4])):
      with self.subTest(x_shape=x_shape, y_shape=y_shape), self.session():
        with self.test_scope():
          x = array_ops.placeholder(dtypes.float32)
          y = array_ops.placeholder(dtypes.float32)
          output = math_ops.matmul(x, y)
        with self.assertRaisesRegex(
            errors.InvalidArgumentError, "ndims must be >= 2"
        ):
          output.eval({
              x: np.ones(x_shape, dtype=np.float32),
              y: np.ones(y_shape, dtype=np.float32),
          })

  def testBatchMatMulV3RejectsMixedComplexAndRealTypes(self):
    # BatchMatMulV3 has separate Ta, Tb and Tout attributes, so complex and
    # non-complex types can be mixed. The XLA kernel must reject such
    # combinations instead of emitting an invalid dot.
    mixed_type_cases = []
    for complex_dtype in sorted(self.complex_tf_types, key=lambda t: t.name):
      mixed_type_cases.extend([
          (dtypes.float32, complex_dtype, dtypes.int32),
          (complex_dtype, dtypes.float32, dtypes.int32),
          (complex_dtype, dtypes.float32, complex_dtype),
          (dtypes.float32, complex_dtype, complex_dtype),
          (complex_dtype, complex_dtype, dtypes.float32),
          (dtypes.float32, dtypes.float32, complex_dtype),
      ])
    for x_dtype, y_dtype, out_dtype in mixed_type_cases:
      with self.subTest(
          x_dtype=x_dtype, y_dtype=y_dtype, out_dtype=out_dtype
      ), self.session():
        with self.test_scope():
          x = array_ops.placeholder(x_dtype)
          y = array_ops.placeholder(y_dtype)
          output = gen_math_ops.batch_mat_mul_v3(
              x, y, Tout=out_dtype, adj_x=True, adj_y=True
          )
        with self.assertRaisesRegex(
            errors.InvalidArgumentError, "complex and non-complex"
        ):
          output.eval({
              x: np.ones([2, 1], dtype=x_dtype.as_numpy_dtype),
              y: np.ones([1, 2], dtype=y_dtype.as_numpy_dtype),
          })

  def testBatchMatMulV3AcceptsComplexTypes(self):
    for dtype in sorted(self.complex_tf_types, key=lambda t: t.name):
      np_dtype = dtype.as_numpy_dtype
      with self.subTest(dtype=dtype), self.session() as sess:
        with self.test_scope():
          x = array_ops.placeholder(dtype)
          y = array_ops.placeholder(dtype)
          output = gen_math_ops.batch_mat_mul_v3(x, y, Tout=dtype)
        result = sess.run(
            output,
            {
                x: np.array([[1 + 1j, 2]], dtype=np_dtype),
                y: np.array([[3], [1j]], dtype=np_dtype),
            },
        )
        self.assertAllClose(np.array([[3 + 5j]], dtype=np_dtype), result)

  def testPad(self):
    for dtype, pad_type in itertools.product(self.numeric_types,
                                             [np.int32, np.int64]):
      self._testBinary(
          array_ops.pad,
          np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype),
          np.array([[1, 2], [2, 1]], dtype=pad_type),
          expected=np.array(
              [[0, 0, 0, 0, 0, 0], [0, 0, 1, 2, 3, 0], [0, 0, 4, 5, 6, 0],
               [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]],
              dtype=dtype))

      self._testBinary(
          lambda x, y: array_ops.pad(x, y, constant_values=7),
          np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype),
          np.array([[0, 3], [2, 1]], dtype=pad_type),
          expected=np.array(
              [[7, 7, 1, 2, 3, 7], [7, 7, 4, 5, 6, 7], [7, 7, 7, 7, 7, 7],
               [7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]],
              dtype=dtype))

  def testPadWithPaddingAboveInt32Max(self):
    # Zero elements, so the padded shape can exceed int32 without allocating.
    for pad in (
        array_ops.pad,
        lambda x, y: array_ops.pad(x, y, constant_values=7),
    ):
      self._testBinary(
          pad,
          np.zeros([0, 2], dtype=np.float32),
          np.array([[0, 0], [2**32 + 1, 0]], dtype=np.int64),
          expected=np.zeros([0, 2**32 + 3], dtype=np.float32),
      )

  def testPadRejectsOverflowingPaddedShape(self):
    with self.assertRaisesRegex(
        errors.InvalidArgumentError,
        "Padded size of dimension 1 overflows int64",
    ):
      self._testBinary(
          array_ops.pad,
          np.ones([1, 2], dtype=np.float32),
          np.array([[0, 0], [2**62, 2**62]], dtype=np.int64),
          expected=None,
      )

    # Zero elements, but the size in bytes overflows int64.
    with self.assertRaisesRegex(
        errors.InvalidArgumentError,
        r"overflow in static extent product: "
        r"dimensions=\[2147483648, 2147483648, 0\]",
    ):
      self._testBinary(
          array_ops.pad,
          np.zeros([1, 1, 0], dtype=np.float32),
          np.array([[2**31 - 1, 0], [2**31 - 1, 0], [0, 0]], dtype=np.int64),
          expected=None,
      )

  def testPadDynamicHighPaddingAboveInt32Max(self):

    def pad_selected_indices(low, high):

      @def_function.function(jit_compile=True)
      def f(mask):
        # The size of `indices` is dynamic, so the high padding is too.
        indices = array_ops.where_v2(mask)[:, 0]
        n = array_ops.shape(indices, out_type=dtypes.int64)[0]
        paddings = array_ops.concat(
            [
                constant_op.constant([[low]], dtype=dtypes.int64),
                array_ops.reshape(high - n, [1, 1]),
            ],
            axis=1,
        )
        return array_ops.pad(indices, paddings)

      return f

    with self.session():
      with self.test_scope():
        mask = constant_op.constant([True, False, True, True])
        self.assertAllEqual(
            self.evaluate(pad_selected_indices(1, 8)(mask)),
            [0, 0, 2, 3, 0, 0, 0, 0, 0],
        )
        with self.assertRaisesRegex(
            errors.InvalidArgumentError,
            "must fit in int32 when its high padding is dynamic",
        ):
          self.evaluate(pad_selected_indices(0, 2**31)(mask))

  def testSymmetricMirrorPad(self):
    mirror_pad = lambda t, paddings: array_ops.pad(t, paddings, "SYMMETRIC")
    for dtype in self.numeric_types:
      self._testBinary(
          mirror_pad,
          np.array(
              [
                  [1, 2, 3],  #
                  [4, 5, 6],  #
              ],
              dtype=dtype),
          np.array([[
              2,
              2,
          ], [3, 3]], dtype=np.int32),
          expected=np.array(
              [
                  [6, 5, 4, 4, 5, 6, 6, 5, 4],  #
                  [3, 2, 1, 1, 2, 3, 3, 2, 1],  #
                  [3, 2, 1, 1, 2, 3, 3, 2, 1],  #
                  [6, 5, 4, 4, 5, 6, 6, 5, 4],  #
                  [6, 5, 4, 4, 5, 6, 6, 5, 4],  #
                  [3, 2, 1, 1, 2, 3, 3, 2, 1],  #
              ],
              dtype=dtype))
      self._testBinary(
          mirror_pad,
          np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype),
          np.array([[0, 0], [0, 0]], dtype=np.int32),
          expected=np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype))

  def testReflectMirrorPad(self):
    mirror_pad = lambda t, paddings: array_ops.pad(t, paddings, "REFLECT")
    for dtype in self.numeric_types:
      self._testBinary(
          mirror_pad,
          np.array(
              [
                  [1, 2, 3],  #
                  [4, 5, 6],  #
              ],
              dtype=dtype),
          np.array([[
              1,
              1,
          ], [2, 2]], dtype=np.int32),
          expected=np.array(
              [
                  [6, 5, 4, 5, 6, 5, 4],  #
                  [3, 2, 1, 2, 3, 2, 1],  #
                  [6, 5, 4, 5, 6, 5, 4],  #
                  [3, 2, 1, 2, 3, 2, 1]
              ],
              dtype=dtype))
      self._testBinary(
          mirror_pad,
          np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype),
          np.array([[0, 0], [0, 0]], dtype=np.int32),
          expected=np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype))
      self._testBinary(
          mirror_pad,
          np.array(
              [
                  [1, 2, 3],  #
                  [4, 5, 6],  #
                  [7, 8, 9]
              ],
              dtype=dtype),
          np.array([[2, 2], [0, 0]], dtype=np.int32),
          expected=np.array(
              [
                  [7, 8, 9],  #
                  [4, 5, 6],  #
                  [1, 2, 3],  #
                  [4, 5, 6],  #
                  [7, 8, 9],  #
                  [4, 5, 6],  #
                  [1, 2, 3]
              ],
              dtype=dtype))
      self._testBinary(
          mirror_pad,
          np.array([
              [[1, 2, 3], [4, 5, 6]],
              [[7, 8, 9], [10, 11, 12]],
          ],
                   dtype=dtype),
          np.array([[0, 0], [1, 1], [1, 1]], dtype=np.int32),
          expected=np.array(
              [
                  [
                      [5, 4, 5, 6, 5],  #
                      [2, 1, 2, 3, 2],  #
                      [5, 4, 5, 6, 5],  #
                      [2, 1, 2, 3, 2],  #
                  ],
                  [
                      [11, 10, 11, 12, 11],  #
                      [8, 7, 8, 9, 8],  #
                      [11, 10, 11, 12, 11],  #
                      [8, 7, 8, 9, 8],  #
                  ]
              ],
              dtype=dtype))

  def testSymmetricMirrorPadGrad(self):
    mirror_pad_grad = lambda t, paddings: gen_array_ops.mirror_pad_grad(
        t, paddings, "SYMMETRIC")
    for dtype in self.numeric_types:
      self._testBinary(
          mirror_pad_grad,
          np.broadcast_to(np.arange(0, 7, dtype=dtype), (3, 2, 1, 7)),
          np.array([
              [1, 1],
              [0, 0],
              [0, 0],
              [2, 2],
          ], dtype=np.int32),
          expected=np.broadcast_to(
              np.array([9, 27, 27], dtype=dtype), (1, 2, 1, 3)))

  def testReflectMirrorPadGrad(self):
    mirror_pad_grad = lambda t, paddings: gen_array_ops.mirror_pad_grad(
        t, paddings, "REFLECT")
    for dtype in self.numeric_types:
      self._testBinary(
          mirror_pad_grad,
          np.broadcast_to(
              np.reshape(np.arange(0, 7, dtype=dtype), (7, 1)), (1, 4, 7, 1)),
          np.array([
              [0, 0],
              [1, 1],
              [2, 2],
              [0, 0],
          ], dtype=np.int32),
          expected=np.broadcast_to(
              np.reshape(np.array([16, 18, 8], dtype=dtype), (3, 1)),
              (1, 2, 3, 1)))

  def testCircularBoundaryPad(self):
    pad = lambda t, paddings: array_ops.pad(t, paddings, "CIRCULAR")
    for dtype in self.numeric_types:
      self._testBinary(
          pad,
          np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype),
          np.array([[1, 1], [2, 2]], dtype=np.int32),
          expected=np.array(
              [
                  [5, 6, 4, 5, 6, 4, 5],  #
                  [2, 3, 1, 2, 3, 1, 2],  #
                  [5, 6, 4, 5, 6, 4, 5],  #
                  [2, 3, 1, 2, 3, 1, 2],  #
              ],
              dtype=dtype))
      # Padding equal to the dimension size wraps around exactly once.
      self._testBinary(
          pad,
          np.array([[1, 2, 3]], dtype=dtype),
          np.array([[0, 0], [3, 3]], dtype=np.int32),
          expected=np.array([[1, 2, 3, 1, 2, 3, 1, 2, 3]], dtype=dtype))
      self._testBinary(
          pad,
          np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype),
          np.array([[0, 0], [0, 0]], dtype=np.int32),
          expected=np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype))

  def testEdgeBoundaryPad(self):
    pad = lambda t, paddings: array_ops.pad(t, paddings, "EDGE")
    for dtype in self.numeric_types:
      self._testBinary(
          pad,
          np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype),
          np.array([[1, 1], [2, 2]], dtype=np.int32),
          expected=np.array(
              [
                  [1, 1, 1, 2, 3, 3, 3],  #
                  [1, 1, 1, 2, 3, 3, 3],  #
                  [4, 4, 4, 5, 6, 6, 6],  #
                  [4, 4, 4, 5, 6, 6, 6],  #
              ],
              dtype=dtype))
      # Edge padding may be larger than the dimension size.
      self._testBinary(
          pad,
          np.array([[7, 8]], dtype=dtype),
          np.array([[0, 0], [3, 4]], dtype=np.int32),
          expected=np.array([[7, 7, 7, 7, 8, 8, 8, 8, 8]], dtype=dtype))

  def testCircularBoundaryPadGrad(self):
    pad_grad = lambda t, paddings: gen_array_ops.boundary_pad_grad(
        t, paddings, "CIRCULAR")
    for dtype in self.numeric_types:
      # Columns: padded positions 0, 1 copy inputs 1, 2 and padded positions
      # 5, 6 copy inputs 0, 1, so [0..6] folds to [2+5, 3+0+6, 4+1]. The three
      # rows fold into one.
      self._testBinary(
          pad_grad,
          np.broadcast_to(np.arange(0, 7, dtype=dtype), (3, 7)),
          np.array([[1, 1], [2, 2]], dtype=np.int32),
          expected=np.array([[21, 27, 15]], dtype=dtype))

  def testEdgeBoundaryPadGrad(self):
    pad_grad = lambda t, paddings: gen_array_ops.boundary_pad_grad(
        t, paddings, "EDGE")
    for dtype in self.numeric_types:
      # Columns: [0..6] folds to [0+1+2, 3, 4+5+6]; the three rows fold into
      # one.
      self._testBinary(
          pad_grad,
          np.broadcast_to(np.arange(0, 7, dtype=dtype), (3, 7)),
          np.array([[1, 1], [2, 2]], dtype=np.int32),
          expected=np.array([[9, 9, 45]], dtype=dtype))

  def testReshape(self):
    for dtype in self.numeric_types:
      self._testBinary(
          array_ops.reshape,
          np.array([], dtype=dtype),
          np.array([0, 4], dtype=np.int32),
          expected=np.zeros(shape=[0, 4], dtype=dtype))
      self._testBinary(
          array_ops.reshape,
          np.array([0, 1, 2, 3, 4, 5], dtype=dtype),
          np.array([2, 3], dtype=np.int32),
          expected=np.array([[0, 1, 2], [3, 4, 5]], dtype=dtype))
      self._testBinary(
          array_ops.reshape,
          np.array([0, 1, 2, 3, 4, 5], dtype=dtype),
          np.array([3, 2], dtype=np.int32),
          expected=np.array([[0, 1], [2, 3], [4, 5]], dtype=dtype))
      self._testBinary(
          array_ops.reshape,
          np.array([0, 1, 2, 3, 4, 5], dtype=dtype),
          np.array([-1, 6], dtype=np.int32),
          expected=np.array([[0, 1, 2, 3, 4, 5]], dtype=dtype))
      self._testBinary(
          array_ops.reshape,
          np.array([0, 1, 2, 3, 4, 5], dtype=dtype),
          np.array([6, -1], dtype=np.int32),
          expected=np.array([[0], [1], [2], [3], [4], [5]], dtype=dtype))
      self._testBinary(
          array_ops.reshape,
          np.array([0, 1, 2, 3, 4, 5], dtype=dtype),
          np.array([2, -1], dtype=np.int32),
          expected=np.array([[0, 1, 2], [3, 4, 5]], dtype=dtype))
      self._testBinary(
          array_ops.reshape,
          np.array([0, 1, 2, 3, 4, 5], dtype=dtype),
          np.array([-1, 3], dtype=np.int32),
          expected=np.array([[0, 1, 2], [3, 4, 5]], dtype=dtype))

  def testSplit(self):
    for dtype in self.numeric_types:
      for axis in [0, -3]:
        self._testBinary(
            lambda x, y: array_ops.split(value=y, num_or_size_splits=3, axis=x),
            np.int32(axis),
            np.array([[[1], [2]], [[3], [4]], [[5], [6]]], dtype=dtype),
            expected=[
                np.array([[[1], [2]]], dtype=dtype),
                np.array([[[3], [4]]], dtype=dtype),
                np.array([[[5], [6]]], dtype=dtype),
            ],
            equality_test=self.ListsAreClose)

      for axis in [1, -2]:
        self._testBinary(
            lambda x, y: array_ops.split(value=y, num_or_size_splits=2, axis=x),
            np.int32(axis),
            np.array([[[1], [2]], [[3], [4]], [[5], [6]]], dtype=dtype),
            expected=[
                np.array([[[1]], [[3]], [[5]]], dtype=dtype),
                np.array([[[2]], [[4]], [[6]]], dtype=dtype),
            ],
            equality_test=self.ListsAreClose)

      def splitvOp(x, y):  # pylint: disable=invalid-name
        return array_ops.split(value=y, num_or_size_splits=[2, 3], axis=x)

      for axis in [1, -1]:
        self._testBinary(
            splitvOp,
            np.int32(axis),
            np.array([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]], dtype=dtype),
            expected=[
                np.array([[0, 1], [5, 6]], dtype=dtype),
                np.array([[2, 3, 4], [7, 8, 9]], dtype=dtype),
            ],
            equality_test=self.ListsAreClose)

  def testTile(self):
    for dtype in self.numeric_types:
      self._testBinary(
          array_ops.tile,
          np.array([[6], [3], [4]], dtype=dtype),
          np.array([2, 0], dtype=np.int32),
          expected=np.empty([6, 0], dtype=dtype))
      self._testBinary(
          array_ops.tile,
          np.array([[6, 3, 4]], dtype=dtype),
          np.array([2, 0], dtype=np.int32),
          expected=np.empty([2, 0], dtype=dtype))
      self._testBinary(
          array_ops.tile,
          np.array([[6]], dtype=dtype),
          np.array([1, 2], dtype=np.int32),
          expected=np.array([[6, 6]], dtype=dtype))
      self._testBinary(
          array_ops.tile,
          np.array([[1], [2]], dtype=dtype),
          np.array([1, 2], dtype=np.int32),
          expected=np.array([[1, 1], [2, 2]], dtype=dtype))
      self._testBinary(
          array_ops.tile,
          np.array([[1, 2], [3, 4]], dtype=dtype),
          np.array([3, 2], dtype=np.int32),
          expected=np.array([[1, 2, 1, 2], [3, 4, 3, 4], [1, 2, 1, 2],
                             [3, 4, 3, 4], [1, 2, 1, 2], [3, 4, 3, 4]],
                            dtype=dtype))
      self._testBinary(
          array_ops.tile,
          np.array([[1, 2], [3, 4]], dtype=dtype),
          np.array([1, 1], dtype=np.int32),
          expected=np.array([[1, 2], [3, 4]], dtype=dtype))
      self._testBinary(
          array_ops.tile,
          np.array([[1, 2]], dtype=dtype),
          np.array([3, 1], dtype=np.int32),
          expected=np.array([[1, 2], [1, 2], [1, 2]], dtype=dtype))

  def testTranspose(self):
    for dtype in self.numeric_types:
      self._testBinary(
          array_ops.transpose,
          np.zeros(shape=[1, 0, 4], dtype=dtype),
          np.array([1, 2, 0], dtype=np.int32),
          expected=np.zeros(shape=[0, 4, 1], dtype=dtype))
      self._testBinary(
          array_ops.transpose,
          np.array([[1, 2], [3, 4]], dtype=dtype),
          np.array([0, 1], dtype=np.int32),
          expected=np.array([[1, 2], [3, 4]], dtype=dtype))
      self._testBinary(
          array_ops.transpose,
          np.array([[1, 2], [3, 4]], dtype=dtype),
          np.array([1, 0], dtype=np.int32),
          expected=np.array([[1, 3], [2, 4]], dtype=dtype))
      self._testBinary(
          array_ops.transpose,
          np.array([[1, 2], [3, 4]], dtype=dtype),
          np.array([-1, 0], dtype=np.int32),
          expected=np.array([[1, 3], [2, 4]], dtype=dtype),
      )
      self._testBinary(
          array_ops.transpose,
          np.zeros(shape=[1, 0, 4], dtype=dtype),
          np.array([-2, -1, -3], dtype=np.int32),
          expected=np.zeros(shape=[0, 4, 1], dtype=dtype),
      )

  def testConjugateTranspose(self):
    for dtype in self.complex_types:
      self._testBinary(
          array_ops.conjugate_transpose,
          np.zeros(shape=[1, 0, 4], dtype=dtype),
          np.array([1, 2, 0], dtype=np.int32),
          expected=np.zeros(shape=[0, 4, 1], dtype=dtype))
      self._testBinary(
          array_ops.conjugate_transpose,
          np.array([[1 - 1j, 2 + 2j], [3 - 3j, 4 + 4j]], dtype=dtype),
          np.array([0, 1], dtype=np.int32),
          expected=np.array([[1 + 1j, 2 - 2j], [3 + 3j, 4 - 4j]], dtype=dtype))
      self._testBinary(
          array_ops.conjugate_transpose,
          np.array([[1 - 1j, 2 + 2j], [3 - 3j, 4 + 4j]], dtype=dtype),
          np.array([1, 0], dtype=np.int32),
          expected=np.array([[1 + 1j, 3 + 3j], [2 - 2j, 4 - 4j]], dtype=dtype),
      )
      self._testBinary(
          array_ops.conjugate_transpose,
          np.array([[1 - 1j, 2 + 2j], [3 - 3j, 4 + 4j]], dtype=dtype),
          np.array([-1, 0], dtype=np.int32),
          expected=np.array([[1 + 1j, 3 + 3j], [2 - 2j, 4 - 4j]], dtype=dtype),
      )

  def testCross(self):
    for dtype in self.float_types:
      self._testBinary(
          gen_math_ops.cross,
          np.zeros((4, 3), dtype=dtype),
          np.zeros((4, 3), dtype=dtype),
          expected=np.zeros((4, 3), dtype=dtype))
      self._testBinary(
          gen_math_ops.cross,
          np.array([1, 2, 3], dtype=dtype),
          np.array([4, 5, 6], dtype=dtype),
          expected=np.array([-3, 6, -3], dtype=dtype))
      self._testBinary(
          gen_math_ops.cross,
          np.array([[1, 2, 3], [10, 11, 12]], dtype=dtype),
          np.array([[4, 5, 6], [40, 50, 60]], dtype=dtype),
          expected=np.array([[-3, 6, -3], [60, -120, 60]], dtype=dtype))

  def testBroadcastArgs(self):
    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([2, 3, 5], dtype=np.int32),
        np.array([1], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([1], dtype=np.int32),
        np.array([2, 3, 5], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([2, 3, 5], dtype=np.int32),
        np.array([5], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([5], dtype=np.int32),
        np.array([2, 3, 5], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([2, 3, 5], dtype=np.int32),
        np.array([3, 5], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([3, 5], dtype=np.int32),
        np.array([2, 3, 5], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([2, 3, 5], dtype=np.int32),
        np.array([3, 1], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([3, 1], dtype=np.int32),
        np.array([2, 3, 5], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([2, 1, 5], dtype=np.int32),
        np.array([3, 1], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([3, 1], dtype=np.int32),
        np.array([2, 1, 5], dtype=np.int32),
        expected=np.array([2, 3, 5], dtype=np.int32))

    self._testBinary(
        array_ops.broadcast_dynamic_shape,
        np.array([2, 3, 5], dtype=np.int64),
        np.array([1], dtype=np.int64),
        expected=np.array([2, 3, 5], dtype=np.int64))

  @test_util.disable_mlir_bridge("Error handling")
  def testBroadcastArgsError(self):
    with self.assertRaisesIncompatibleShapesError():
      self._testBinary(
          array_ops.broadcast_dynamic_shape,
          np.array([1, 2, 3], dtype=np.int32),
          np.array([4, 5, 6], dtype=np.int32),
          expected=None)

  def testBroadcastTo(self):
    for dtype in self.all_types:
      x = np.random.randint(0, high=100, size=[2, 3])
      self._testBinary(
          array_ops.broadcast_to,
          x,
          np.array([2, 3], dtype=np.int32),
          expected=x)
      self._testBinary(
          array_ops.broadcast_to,
          np.zeros([2, 3], dtype=dtype),
          np.array([2, 2, 3], dtype=np.int32),
          expected=np.zeros([2, 2, 3], dtype=dtype))

      x = np.arange(2).reshape((2, 1)).astype(dtype)
      self._testBinary(
          array_ops.broadcast_to,
          x,
          np.array([2, 2, 3], dtype=np.int32),
          expected=np.tile(x, (2, 1, 3)))

      x = np.arange(3).reshape((3, 1, 1, 1)).astype(dtype)
      self._testBinary(
          array_ops.broadcast_to,
          x,
          np.array((3, 7, 8, 9), dtype=np.int32),
          expected=np.tile(x, (1, 7, 8, 9)))

  def testBroadcastToRejectsIncompatibleShapes(self):
    # xla::BroadcastTo tiles an input dimension into an output dimension that
    # is a multiple of it, but TensorFlow only broadcasts dimensions of size 1.
    for shape in ([2, 6], [2, 4]):
      with self.subTest(shape=shape):
        with self.assertRaisesRegex(
            errors.InvalidArgumentError,
            r"Incompatible shapes: \[1,2\] vs\. \[%d,%d\]" % tuple(shape),
        ):
          self._testBinary(
              array_ops.broadcast_to,
              np.array([[1, 2]], dtype=np.float32),
              np.array(shape, dtype=np.int32),
              expected=None,
          )
    # A shape of unknown length keeps graph shape inference from checking the
    # ranks first.
    with self.session() as session:
      with self.test_scope():
        x = array_ops.placeholder(dtypes.float32, [2, 2, 3])
        shape = array_ops.placeholder(dtypes.int32, [None])
        output = array_ops.broadcast_to(x, shape)
      with self.assertRaisesRegex(
          errors.InvalidArgumentError,
          r"Rank of input \(3\) must be no greater than rank of output "
          r"shape \(2\)",
      ):
        session.run(
            output,
            {
                x: np.ones([2, 2, 3], dtype=np.float32),
                shape: np.array([2, 3], dtype=np.int32),
            },
        )

  def testBroadcastToEmptyOutput(self):
    # Only a dimension of size 1 can be broadcast to size 0.
    with self.assertRaisesRegex(
        errors.InvalidArgumentError, r"Incompatible shapes: \[2\] vs\. \[0\]"
    ):
      self._testBinary(
          array_ops.broadcast_to,
          np.array([1, 2], dtype=np.float32),
          np.array([0], dtype=np.int32),
          expected=None,
      )
    self._testBinary(
        array_ops.broadcast_to,
        np.array([7], dtype=np.float32),
        np.array([0], dtype=np.int32),
        expected=np.zeros([0], dtype=np.float32),
    )
    self._testBinary(
        array_ops.broadcast_to,
        np.zeros([0], dtype=np.float32),
        np.array([2, 0], dtype=np.int32),
        expected=np.zeros([2, 0], dtype=np.float32),
    )

  def testBroadcastToDynamicOutputDimension(self):
    if "GPU" in self.device:
      self.skipTest(
          "XLA:GPU's dynamic padder doesn't support the dynamic "
          "select that boolean_mask produces."
      )

    # n is only known at run time, where it equals the input dimension 2, but
    # its bound is 4, so comparing bounds would wrongly reject this broadcast.
    # Taking n from a shape keeps XLA from compiling mask as a constant.
    @def_function.function(jit_compile=True)
    def f(x, mask):
      n = array_ops.shape(array_ops.boolean_mask(mask, mask))[0]
      return array_ops.broadcast_to(
          x, array_ops.concat([[3], array_ops.reshape(n, [1])], 0)
      )

    with self.session() as session:
      with self.test_scope():
        x = array_ops.placeholder(dtypes.float32, shape=[2])
        mask = array_ops.placeholder(dtypes.bool, shape=[4])
        output = f(x, mask)
      result = session.run(
          output, {x: [1.0, 2.0], mask: [True, False, True, False]}
      )
    self.assertAllClose(result, [[1.0, 2.0]] * 3)

  def testDynamicDimensionLongerThanStaticOne(self):
    # TensorFlow rejects these shapes, but XLA can't check them at run time,
    # so the dynamic dimension is cut to the static size of the other operand.
    @def_function.function(jit_compile=True)
    def f(x, y):
      y = array_ops.boolean_mask(y, y > 0)
      return math_ops.subtract(x, y), math_ops.subtract(y, x)

    with self.session() as session:
      with self.device_scope():
        x = array_ops.placeholder(dtypes.float32, shape=[4])
        y = array_ops.placeholder(dtypes.float32, shape=[4096])
        output = f(x, y)
      # Run it several times, since writing past an output's buffer may only
      # corrupt later allocations.
      for _ in range(10):
        result = session.run(
            output,
            {
                x: [10.0, 20.0, 30.0, 40.0],
                y: np.arange(1, 4097, dtype=np.float32),
            },
        )
        self.assertAllClose(
            result,
            ([9.0, 18.0, 27.0, 36.0], [-9.0, -18.0, -27.0, -36.0]),
        )

  def testMulGradientOnBoundedDynamicDimension(self):
    # tf.slice(x, [0], [n]), where n is itself only known at runtime, has an
    # output size that's bounded by x's static shape but not statically
    # known. Multiplying that result against a differently-shaped static
    # tensor and differentiating used to fail XLA compilation in
    # BroadcastGradientArgs, which resolved the dynamic dimension to its
    # upper bound and rejected it as incompatible with the static side even
    # though the two are equal at runtime (see GitHub issue #119382).
    with self.session() as sess:
      with self.test_scope():
        x = array_ops.placeholder(dtypes.float32, shape=[5])
        mask = array_ops.placeholder(dtypes.bool, shape=[3])
        weights = constant_op.constant([1.0, -2.0], dtype=dtypes.float32)
        n = math_ops.reduce_sum(math_ops.cast(mask, dtypes.int32))
        sliced = array_ops.slice(x, [0], [n])
        out = math_ops.reduce_sum(sliced * weights)
        grad = gradients_impl.gradients(out, x)[0]
      result = sess.run(
          grad,
          feed_dict={
              x: [-2.0, -1.0, 0.0, 1.0, 2.0],
              mask: [True, False, True],
          },
      )
    self.assertAllClose(result, [1.0, -2.0, 0.0, 0.0, 0.0])

  def testRealDivRejectsIntTypes(self):
    jit_real_div = def_function.function(
        gen_math_ops.real_div, jit_compile=True
    )

    for dtype in self.int_types:
      with self.subTest(dtype=dtype):
        with self.session() as sess, self.device_scope():
          x = array_ops.placeholder(dtype, shape=[2])
          y = array_ops.placeholder(dtype, shape=[2])
          out = gen_math_ops.real_div(x, y)
          with self.assertRaisesRegex(
              errors.InvalidArgumentError,
              "No OpKernel was registered to support Op 'RealDiv'",
          ):
            sess.run(
                out,
                feed_dict={
                    x: np.array([3, 5], dtype=dtype),
                    y: np.array([2, 2], dtype=dtype),
                },
            )

        with self.session() as sess, self.device_scope():
          x = array_ops.placeholder(dtype, shape=[2])
          y = array_ops.placeholder(dtype, shape=[2])
          out = jit_real_div(x, y)
          with self.assertRaisesRegex(
              errors.InvalidArgumentError,
              r"No registered 'RealDiv' OpKernel",
          ):
            sess.run(
                out,
                feed_dict={
                    x: np.array([3, 5], dtype=dtype),
                    y: np.array([2, 2], dtype=dtype),
                },
            )


if __name__ == "__main__":
  googletest.main()
