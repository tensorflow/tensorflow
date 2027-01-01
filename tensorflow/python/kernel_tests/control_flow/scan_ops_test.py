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
"""Functional tests for scan ops."""

from absl.testing import parameterized
import numpy as np

from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors_impl
from tensorflow.python.framework import ops
from tensorflow.python.framework import test_util
from tensorflow.python.ops import gradient_checker
from tensorflow.python.ops import math_ops
from tensorflow.python.platform import test


def numpy_reverse(x, axis):
  length = len(x.shape)
  if axis < 0:
    axis = length + axis

  ix = [
      slice(None, None, -1) if i == axis else slice(None) for i in range(length)
  ]
  return x[tuple(ix)]


def handle_options(func, x, axis, exclusive, reverse):
  """Adds tf options to numpy scan ops."""
  length = len(x.shape)
  if axis < 0:
    axis = length + axis

  if reverse:
    x = numpy_reverse(x, axis)

  if exclusive:
    ix_head = [slice(0, 1) if i == axis else slice(None) for i in range(length)]
    ix_init = [
        slice(0, -1) if i == axis else slice(None) for i in range(length)
    ]
    if func == np.cumsum:
      init = np.zeros_like(x[tuple(ix_head)])
    elif func == np.cumprod:
      init = np.ones_like(x[tuple(ix_head)])
    else:
      raise ValueError("Unknown scan function.")
    x = np.concatenate([init, func(x[tuple(ix_init)], axis)], axis=axis)
  else:
    x = func(x, axis=axis)

  if reverse:
    x = numpy_reverse(x, axis)
  return x


class CumsumTest(test.TestCase):

  valid_dtypes = [
      np.int32,
      np.int64,
      np.float16,
      np.float32,
      np.float64,
      np.complex64,
      np.complex128,
      dtypes.bfloat16.as_numpy_dtype,
  ]

  def _compare(self, x, axis, exclusive, reverse):
    np_out = handle_options(np.cumsum, x, axis, exclusive, reverse)
    with self.cached_session():
      tf_out = math_ops.cumsum(x, axis, exclusive, reverse).eval()

    self.assertAllClose(np_out, tf_out)

  def _compareAll(self, x, axis):
    for exclusive in [True, False]:
      for reverse in [True, False]:
        self._compare(x, axis, exclusive, reverse)

  @test_util.run_deprecated_v1
  def testEmpty(self):
    for dtype in self.valid_dtypes:
      x = np.zeros([0]).astype(dtype)
      for axis in (-1, 0):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def testAxisType(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 6).reshape([5]).astype(dtype)
      for axis_dtype in [dtypes.int64, dtypes.int32]:
        with self.cached_session():
          axis = constant_op.constant(0, axis_dtype)
          tf_out = math_ops.cumsum(x, axis).eval()

  @test_util.run_deprecated_v1
  def testNaN(self):
    for dtype in (
        np.float16,
        np.float32,
        np.float64,
        dtypes.bfloat16.as_numpy_dtype,
    ):
      for nan_idx in range(0, 5):
        x = np.arange(1, 6).reshape([5]).astype(dtype)
        x[nan_idx] = np.nan
        for axis in (-1, 0):
          self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test1D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 6).reshape([5]).astype(dtype)
      for axis in (-1, 0):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test2D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(0, 10).reshape([2, 5]).astype(dtype)
      for axis in (-2, -1, 0, 1):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test3D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(0, 20).reshape([2, 2, 5]).astype(dtype)
      for axis in (-3, -2, -1, 0, 1, 2):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test6D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 145).reshape([2, 2, 3, 3, 2, 2]).astype(dtype)
      for axis in range(-6, 6, 3):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  @test_util.disable_xla("b/123860949")  # The computation is constant folded
  def testLarge(self):
    for dtype in self.valid_dtypes:
      if np.__version__ >= np.lib.NumpyVersion("2.0.0") and dtype == np.float16:
        continue
      if dtype == dtypes.bfloat16.as_numpy_dtype:
        # https://github.com/numpy/numpy/issues/27709, which might be fixed
        # in some numpy version after 2.1.3.
        continue

      x = np.ones([1000000], dtype=dtype) / 1024
      self._compareAll(x, 0)

  def testInvalidAxis(self):
    x = np.arange(0, 10).reshape([2, 5]).astype(np.float32)
    input_tensor = ops.convert_to_tensor(x)
    with self.session():
      with self.assertRaisesWithPredicateMatch(
          errors_impl.InvalidArgumentError,
          lambda e: "Expected scan axis in the range [-2, 2)" in str(e)):
        math_ops.cumsum(input_tensor, -3).eval()
      with self.assertRaisesWithPredicateMatch(
          errors_impl.InvalidArgumentError,
          lambda e: "Expected scan axis in the range [-2, 2)" in str(e)):
        math_ops.cumsum(input_tensor, 2).eval()
      with self.assertRaisesWithPredicateMatch(
          errors_impl.InvalidArgumentError,
          lambda e: "axis must be a scalar" in str(e)):
        math_ops.cumsum(input_tensor, [0]).eval()

  def _compareGradient(self, shape, axis, exclusive, reverse):
    x = np.arange(0, 50).reshape(shape).astype(np.float64)
    with self.cached_session():
      t = ops.convert_to_tensor(x)
      result = math_ops.cumsum(t, axis, exclusive, reverse)
      jacob_t, jacob_n = gradient_checker.compute_gradient(
          t, shape, result, shape, x_init_value=x, delta=1)
    self.assertAllClose(jacob_t, jacob_n, rtol=1e-8, atol=1e-8)

  @test_util.run_deprecated_v1
  def testGradient(self):
    for axis in (-1, 0):
      self._compareGradient([50], axis, False, False)

  @test_util.run_deprecated_v1
  def testGradientReverse(self):
    for axis in (-1, 0):
      self._compareGradient([50], axis, False, True)

  @test_util.run_deprecated_v1
  def testGradientExclusive(self):
    for axis in (-1, 0):
      self._compareGradient([50], axis, True, False)

  @test_util.run_deprecated_v1
  def testGradientExclusiveReverse(self):
    for axis in (-1, 0):
      self._compareGradient([50], axis, True, True)

  @test_util.run_deprecated_v1
  def testGradient2D(self):
    for axis in (-1, 0, 1):
      for exclusive in [True, False]:
        for reverse in [True, False]:
          self._compareGradient([5, 10], axis, exclusive, reverse)


class CumprodTest(test.TestCase):

  valid_dtypes = [
      np.int32,
      np.int64,
      np.float16,
      np.float32,
      np.float64,
      np.complex64,
      np.complex128,
      dtypes.bfloat16.as_numpy_dtype,
  ]

  def _compare(self, x, axis, exclusive, reverse):
    np_out = handle_options(np.cumprod, x, axis, exclusive, reverse)
    with self.cached_session():
      tf_out = math_ops.cumprod(x, axis, exclusive, reverse).eval()

    atol = rtol = 1e-6
    if x.dtype == dtypes.bfloat16.as_numpy_dtype:
      atol = rtol = 1e-2
    self.assertAllClose(np_out, tf_out, atol=atol, rtol=rtol)

  def _compareAll(self, x, axis):
    for exclusive in [True, False]:
      for reverse in [True, False]:
        self._compare(x, axis, exclusive, reverse)

  @test_util.run_deprecated_v1
  def testEmpty(self):
    for dtype in self.valid_dtypes:
      x = np.zeros([0]).astype(dtype)
      for axis in (-1, 0):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def testAxisType(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 6).reshape([5]).astype(dtype)
      for axis_dtype in [dtypes.int64, dtypes.int32]:
        with self.cached_session():
          axis = constant_op.constant(0, axis_dtype)
          tf_out = math_ops.cumprod(x, axis).eval()

  @test_util.run_deprecated_v1
  def testNaN(self):
    for dtype in (np.float16, np.float32, np.float64):
      for nan_idx in range(0, 5):
        x = np.arange(1, 6).reshape([5]).astype(dtype)
        x[nan_idx] = np.nan
        for axis in (-1, 0):
          self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test1D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 6).reshape([5]).astype(dtype)
      for axis in (-1, 0):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test2D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 11).reshape([2, 5]).astype(dtype)
      for axis in (-2, -1, 0, 1):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test3D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 21).reshape([2, 2, 5]).astype(dtype)
      for axis in (-3, -2, -1, 0, 1, 2):
        self._compareAll(x, axis)

  @test_util.run_deprecated_v1
  def test6D(self):
    for dtype in self.valid_dtypes:
      x = np.arange(1, 145).reshape([2, 2, 3, 3, 2, 2]).astype(dtype)
      for axis in range(-6, 6, 3):
        self._compareAll(x, axis)

  def testInvalidAxis(self):
    x = np.arange(0, 10).reshape([2, 5]).astype(np.float32)
    input_tensor = ops.convert_to_tensor(x)
    with self.session():
      with self.assertRaisesWithPredicateMatch(
          errors_impl.InvalidArgumentError,
          lambda e: "Expected scan axis in the range [-2, 2)" in str(e)):
        math_ops.cumprod(input_tensor, -3).eval()
      with self.assertRaisesWithPredicateMatch(
          errors_impl.InvalidArgumentError,
          lambda e: "Expected scan axis in the range [-2, 2)" in str(e)):
        math_ops.cumprod(input_tensor, 2).eval()
      with self.assertRaisesWithPredicateMatch(
          errors_impl.InvalidArgumentError,
          lambda e: "axis must be a scalar" in str(e)):
        math_ops.cumprod(input_tensor, [0]).eval()

  def _compareGradient(self, shape, axis, exclusive, reverse):
    x = np.arange(1, 9).reshape(shape).astype(np.float64)
    with self.cached_session():
      t = ops.convert_to_tensor(x)
      result = math_ops.cumprod(t, axis, exclusive, reverse)
      jacob_t, jacob_n = gradient_checker.compute_gradient(
          t, shape, result, shape, x_init_value=x, delta=1)
    self.assertAllClose(jacob_t, jacob_n, rtol=1e-8, atol=1e-8)

  @test_util.run_deprecated_v1
  def testGradient(self):
    for axis in (-1, 0):
      self._compareGradient([8], axis, False, False)

  @test_util.run_deprecated_v1
  def testGradientReverse(self):
    for axis in (-1, 0):
      self._compareGradient([8], axis, False, True)

  @test_util.run_deprecated_v1
  def testGradientExclusive(self):
    for axis in (-1, 0):
      self._compareGradient([8], axis, True, False)

  @test_util.run_deprecated_v1
  def testGradientExclusiveReverse(self):
    for axis in (-1, 0):
      self._compareGradient([8], axis, True, True)

  @test_util.run_deprecated_v1
  def testGradient2D(self):
    for axis in (-2, -1, 0, 1):
      for exclusive in [True, False]:
        for reverse in [True, False]:
          self._compareGradient([2, 4], axis, exclusive, reverse)


@test_util.run_all_in_graph_and_eager_modes
class LowPrecisionScanAccumulationTest(test.TestCase, parameterized.TestCase):
  """Module-level test covering cumsum, cumprod, and cumulative_logsumexp.

  bfloat16 and float16 keep only ~8 / ~10 mantissa bits, so accumulating a long
  sequence directly in the 16-bit type rounds the running total at every step
  and drifts far from the exact result. Both the CPU kernel (see #115731) and
  the GPU kernel (see #118192) now accumulate in float32 and cast the result
  back to the input dtype.

  On CPU, the output matches sequential float32 accumulation bit-for-bit
  (assertAllEqual). On GPU, the hierarchical CUB BlockScan runs in float32 with
  a different tree reduction order than sequential CPU, so assertAllClose is
  used with a tight tolerance covering float32 rounding at 16-bit boundaries.
  """

  @parameterized.parameters(
      (dtypes.bfloat16,),
      (dtypes.float16,),
  )
  def testLowPrecisionAccuracyVsExact(self, dtype):
    # Regression for #115731: on CPU the bfloat16/float16 running total used to
    # be accumulated in the 16-bit type and drifted far from the exact result.
    # It should now be close to a float64 reference. A local `RandomState` is
    # used rather than `np.random.seed`, which would mutate the global NumPy
    # PRNG state and can make unrelated tests order-dependent.
    rng = np.random.RandomState(0)
    x = rng.randn(10000).astype(np.float64)
    x_low = constant_op.constant(x, dtype=dtype)

    with test_util.force_cpu():
      got = self.evaluate(math_ops.cast(math_ops.cumsum(x_low), dtypes.float64))
    exact = np.cumsum(x)
    relative_error = np.linalg.norm(got - exact) / np.linalg.norm(exact)
    self.assertLess(relative_error, 1e-2)

  @parameterized.parameters(
      (dtypes.bfloat16, 4e-3),
      (dtypes.float16, 5e-4),
  )
  def testLowPrecisionAccuracyVsExactGpu(self, dtype, max_rel_err):
    # Regression for #118192: on GPU the bfloat16/float16 CUB scan now
    # accumulates in float32, matching CPU and XLA accuracy.
    if not test_util.is_gpu_available():
      self.skipTest("GPU not available")
    rng = np.random.RandomState(0)
    x = rng.randn(10000).astype(np.float64)
    x_low = constant_op.constant(x, dtype=dtype)

    with test_util.force_gpu():
      got = self.evaluate(math_ops.cast(math_ops.cumsum(x_low), dtypes.float64))
    exact = np.cumsum(x)
    relative_error = np.linalg.norm(got - exact) / np.linalg.norm(exact)
    self.assertLess(relative_error, max_rel_err)

  @parameterized.parameters(*[
      (op_name, dtype, axis, exclusive, reverse)
      for op_name in ("cumsum", "cumprod", "cumulative_logsumexp")
      for dtype in (dtypes.bfloat16, dtypes.float16)
      for axis in (0, 1, -1)
      for exclusive in (False, True)
      for reverse in (False, True)
  ])
  def testLowPrecisionAccumulatesInFloat32(
      self, op_name, dtype, axis, exclusive, reverse
  ):
    op = getattr(math_ops, op_name)
    # A local `RandomState` is used rather than `np.random.seed`, which would
    # mutate the global NumPy PRNG state and can make unrelated tests
    # order-dependent.
    rng = np.random.RandomState(0)
    x = rng.randn(100, 50).astype(np.float32)
    if op_name == "cumprod":
      # Center the input near 1 so the running product stays within a range
      # where the 16-bit and float32 accumulations actually differ. Raw
      # standard-normal values collapse to 0 (or overflow) within a few steps,
      # which would make the comparison vacuous.
      x = 1.0 + 0.05 * x
    x_low = constant_op.constant(x, dtype=dtype)

    with test_util.force_cpu():
      tf_out = op(x_low, axis=axis, exclusive=exclusive, reverse=reverse)
      self.assertEqual(tf_out.dtype, dtype)

      # Reference: upcast the 16-bit input to float32, run the scan there, and
      # cast the result back. This is exactly what the CPU kernel performs, so
      # the two agree bit-for-bit.
      expected = math_ops.cast(
          op(
              math_ops.cast(x_low, dtypes.float32),
              axis=axis,
              exclusive=exclusive,
              reverse=reverse,
          ),
          dtype,
      )
    self.assertAllEqual(tf_out, expected)

  @parameterized.parameters(*[
      (op_name, dtype, axis, exclusive, reverse)
      for op_name in ("cumsum", "cumprod", "cumulative_logsumexp")
      for dtype in (dtypes.bfloat16, dtypes.float16)
      for axis in (0, 1, -1)
      for exclusive in (False, True)
      for reverse in (False, True)
  ])
  def testLowPrecisionAccumulatesInFloat32Gpu(
      self, op_name, dtype, axis, exclusive, reverse
  ):
    if not test_util.is_gpu_available():
      self.skipTest("GPU not available")
    op = getattr(math_ops, op_name)
    rng = np.random.RandomState(0)
    x = rng.randn(100, 50).astype(np.float32)
    if op_name == "cumprod":
      x = 1.0 + 0.05 * x
    x_low = constant_op.constant(x, dtype=dtype)

    with test_util.force_gpu():
      tf_out_tensor = op(x_low, axis=axis, exclusive=exclusive, reverse=reverse)
      self.assertEqual(tf_out_tensor.dtype, dtype)
      tf_out = self.evaluate(math_ops.cast(tf_out_tensor, dtypes.float32))
      expected = self.evaluate(
          math_ops.cast(
              math_ops.cast(
                  op(
                      math_ops.cast(x_low, dtypes.float32),
                      axis=axis,
                      exclusive=exclusive,
                      reverse=reverse,
                  ),
                  dtype,
              ),
              dtypes.float32,
          )
      )
    # Parallel CUB BlockScan in float32 can differ from sequential float32 by
    # ~1 ULP of the 16-bit output type at rounding boundaries.
    tol = 1e-2 if dtype == dtypes.bfloat16 else 2e-3
    self.assertAllClose(
        tf_out,
        expected,
        rtol=tol,
        atol=tol,
    )

  def testSmallIncrementNoSaturationGpu(self):
    if not test_util.is_gpu_available():
      self.skipTest("GPU not available")
    x = constant_op.constant([0.001] * 50000, dtype=dtypes.bfloat16)
    with test_util.force_gpu():
      got = self.evaluate(math_ops.cast(math_ops.cumsum(x), dtypes.float32))
      expected = self.evaluate(
          math_ops.cumsum(math_ops.cast(x, dtypes.float32))
      )
    self.assertAllClose(got[-1], expected[-1], rtol=1e-2, atol=1e-2)

  def testBf16CumprodMatchesFloat32Gpu(self):
    if not test_util.is_gpu_available():
      self.skipTest("GPU not available")
    rng = np.random.RandomState(0)
    x = (1.0 + 0.05 * rng.randn(200)).astype(np.float32)
    x_bf16 = constant_op.constant(x, dtype=dtypes.bfloat16)
    with test_util.force_gpu():
      got = self.evaluate(
          math_ops.cast(math_ops.cumprod(x_bf16), dtypes.float64)
      )
      exact = np.cumprod(
          self.evaluate(math_ops.cast(x_bf16, dtypes.float64))
      )
    relative_error = np.linalg.norm(got - exact) / np.linalg.norm(exact)
    self.assertLess(relative_error, 1e-2)

  @parameterized.parameters(
      (dtypes.bfloat16,),
      (dtypes.float16,),
  )
  def testCumulativeLogSumExpSpecialValuesGpu(self, dtype):
    if not test_util.is_gpu_available():
      self.skipTest("GPU not available")
    x = constant_op.constant(
        [-np.inf, -np.inf, 0.0, 0.0, 0.0, -np.inf], dtype=dtype
    )
    with test_util.force_gpu():
      got_inc = self.evaluate(
          math_ops.cast(
              math_ops.cumulative_logsumexp(x, exclusive=False), dtypes.float32
          )
      )
      got_exc = self.evaluate(
          math_ops.cast(
              math_ops.cumulative_logsumexp(x, exclusive=True), dtypes.float32
          )
      )
    self.assertFalse(np.any(np.isnan(got_inc)))
    self.assertFalse(np.any(np.isnan(got_exc)))
    self.assertEqual(got_exc[0], -np.inf)
    self.assertEqual(got_exc[1], -np.inf)
    self.assertEqual(got_exc[2], -np.inf)
    self.assertAllClose(got_exc[3:], [0.0, np.log(2.0), np.log(3.0)], atol=1e-2)


if __name__ == "__main__":
  test.main()
