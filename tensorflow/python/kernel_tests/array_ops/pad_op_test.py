# Copyright 2015 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for tensorflow.ops.nn_ops.Pad."""

import numpy as np

from tensorflow.python.eager import backprop
from tensorflow.python.eager import def_function
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors
from tensorflow.python.framework import ops
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import gen_array_ops
from tensorflow.python.ops import gradient_checker_v2
from tensorflow.python.ops import math_ops
from tensorflow.python.platform import test


class PadOpTest(test.TestCase):

  def setUp(self):
    super().setUp()
    # Create mapping between TensorFlow quantized types and numpy types.
    self._quint8 = np.dtype([("quint8", np.uint8)])
    self._qint8 = np.dtype([("qint8", np.int8)])
    self._qint32 = np.dtype([("qint32", np.int32)])

  def _npPad(self, inp, paddings, mode, constant_values=0):
    # NumPy calls CIRCULAR "wrap"; the other modes share their NumPy names.
    mode = {"circular": "wrap"}.get(mode.lower(), mode.lower())
    if mode == "constant":
      return np.pad(inp, paddings, mode=mode, constant_values=constant_values)
    else:
      return np.pad(inp, paddings, mode=mode)

  def _boundaryPadValid(self, shape, paddings, mode):
    """Whether `paddings` are valid for `shape` in CIRCULAR/EDGE mode."""
    mode = mode.upper()
    for size, (before, after) in zip(shape, paddings):
      if mode == "CIRCULAR" and max(before, after) > size:
        return False
      if mode == "EDGE" and size == 0 and before + after > 0:
        return False
    return True

  def testNpPad(self):
    self.assertAllEqual(
        np.array([[0, 0, 0, 0, 0, 0],
                  [0, 3, 3, 0, 0, 0],
                  [0, 4, 4, 0, 0, 0],
                  [0, 5, 5, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0]]),
        self._npPad(
            np.array([[3, 3], [4, 4], [5, 5]]),
            [[1, 2], [1, 3]],
            mode="constant"))

    self.assertAllEqual(
        np.array([[1, 1, 1, 1, 1, 1],
                  [1, 3, 3, 1, 1, 1],
                  [1, 4, 4, 1, 1, 1],
                  [1, 5, 5, 1, 1, 1],
                  [1, 1, 1, 1, 1, 1],
                  [1, 1, 1, 1, 1, 1]]),
        self._npPad(
            np.array([[3, 3], [4, 4], [5, 5]]),
            [[1, 2], [1, 3]],
            mode="constant", constant_values=1))

    self.assertAllEqual(
        np.array([[4, 3, 4, 9, 4, 3],
                  [1, 0, 1, 2, 1, 0],
                  [4, 3, 4, 9, 4, 3],
                  [1, 0, 1, 2, 1, 0]]),
        self._npPad(
            np.array([[0, 1, 2], [3, 4, 9]]),
            [[1, 1], [1, 2]],
            mode="reflect"))

    self.assertAllEqual(
        np.array([[0, 0, 1, 2, 2, 1],
                  [0, 0, 1, 2, 2, 1],
                  [3, 3, 4, 9, 9, 4],
                  [3, 3, 4, 9, 9, 4]]),
        self._npPad(
            np.array([[0, 1, 2], [3, 4, 9]]),
            [[1, 1], [1, 2]],
            mode="symmetric"))

  def _testPad(self, np_inputs, paddings, mode, constant_values):
    np_val = self._npPad(np_inputs, paddings, mode=mode,
                         constant_values=constant_values)
    for use_gpu in [True, False]:
      with test_util.device(use_gpu=use_gpu):
        tf_val = array_ops.pad(np_inputs, paddings, mode=mode,
                               constant_values=constant_values)
        out = self.evaluate(tf_val)

        if np_inputs.dtype in [self._qint8, self._quint8, self._qint32]:
          # Cast quantized types back to their numpy equivalents.
          np_val = np_val.astype(np_inputs.dtype[0])

      self.assertAllEqual(np_val, out)
      self.assertShapeEqual(np_val, tf_val)

  def _testGradient(self,
                    x,
                    a,
                    mode,
                    constant_values,
                    paddings_dtype=dtypes.int32):

    def pad(x):
      return array_ops.pad(
          x,
          ops.convert_to_tensor(a, paddings_dtype),
          mode=mode,
          constant_values=constant_values)

    with self.cached_session():
      jacob_t, jacob_n = gradient_checker_v2.compute_gradient(pad, [x])
      if x.dtype == dtypes.bfloat16.as_numpy_dtype:
        # Compare bf16 analytical gradients to fp32 numerical gradients.
        x_fp32 = constant_op.constant(x, shape=x.shape, dtype=dtypes.float32)
        _, jacob_n = gradient_checker_v2.compute_gradient(pad, [x_fp32])
      tol = 1e-3 if x.dtype == np.float16 else 4e-5
      self.assertAllClose(jacob_t, jacob_n, rtol=tol, atol=tol)

  def _testAll(self, np_inputs, paddings, constant_values):
    for mode in ("CONSTANT", "REFLECT", "SYMMETRIC", "CIRCULAR", "EDGE",
                 "reflect", "symmetric", "constant", "circular", "edge"):
      if not self._boundaryPadValid(np_inputs.shape, paddings, mode):
        continue
      # Zero-sized input is not allowed for REFLECT mode, but we still want
      # zero-sized input test cases for the other modes.
      if not np_inputs.size and mode.upper() == "REFLECT":
        continue
      # Empty tensor is not allowed for MirrorPad.
      if 0 in np_inputs.shape and mode.upper() in ["REFLECT", "SYMMETRIC"]:
        continue
      self._testPad(
          np_inputs, paddings, mode=mode, constant_values=constant_values)
      if np_inputs.dtype in [
          np.float32, np.float16, dtypes.bfloat16.as_numpy_dtype
      ]:
        self._testGradient(
            np_inputs, paddings, mode=mode, constant_values=constant_values)

  def testInputDims(self):
    with test_util.use_gpu():
      with self.assertRaisesRegex((ValueError, errors.InvalidArgumentError),
                                  "Shape must be rank 1 but is rank 6|"
                                  "paddings must be the rank of inputs"):
        array_ops.pad(array_ops.reshape(
            [1, 2], shape=[1, 2, 1, 1, 1, 1]),
                      array_ops.reshape(
                          [1, 2], shape=[1, 2]))

  def testPaddingsDim(self):
    with test_util.use_gpu():
      with self.assertRaisesRegex((ValueError, errors.InvalidArgumentError),
                                  "Shape must be rank 2 but is rank 1|"
                                  "paddings must be a matrix with 2 columns"):
        array_ops.pad(array_ops.reshape(
            [1, 2], shape=[1, 2]),
                      array_ops.reshape(
                          [1, 2], shape=[2]))

  def testPaddingsDim2(self):
    with test_util.use_gpu():
      with self.assertRaisesRegex((ValueError, errors.InvalidArgumentError),
                                  "Dimension must be 2 but is 1|"
                                  "paddings must be a matrix with 2 columns"):
        array_ops.pad(array_ops.reshape(
            [1, 2], shape=[1, 2]),
                      array_ops.reshape(
                          [1, 2], shape=[2, 1]))

  def testPaddingsDim3(self):
    with test_util.use_gpu():
      with self.assertRaisesRegex((ValueError, errors.InvalidArgumentError),
                                  "Shape must be rank 1 but is rank 2|"
                                  "paddings must be the rank of inputs"):
        array_ops.pad(array_ops.reshape(
            [1, 2], shape=[1, 2]),
                      array_ops.reshape(
                          [1, 2], shape=[1, 2]))

  def testPaddingsDim4(self):
    with test_util.use_gpu():
      with self.assertRaisesRegex((ValueError, errors.InvalidArgumentError),
                                  "Shape must be rank 3 but is rank 2|"
                                  "paddings must be the rank of inputs"):
        array_ops.pad(array_ops.reshape(
            [1, 2], shape=[1, 2]),
                      array_ops.reshape(
                          [1, 2, 3, 4, 5, 6], shape=[3, 2]))

  def testPaddingsNonNegative(self):
    with test_util.use_gpu():
      with self.assertRaisesRegex((ValueError, errors.InvalidArgumentError),
                                  "must be non-negative"):
        array_ops.pad(constant_op.constant(
            [1], shape=[1]),
                      constant_op.constant(
                          [-1, 0], shape=[1, 2]))

  def testPaddingsNonNegative2(self):
    with test_util.use_gpu():
      with self.assertRaisesRegex((ValueError, errors.InvalidArgumentError),
                                  "must be non-negative"):
        array_ops.pad(constant_op.constant(
            [1], shape=[1]),
                      constant_op.constant(
                          [-1, 0], shape=[1, 2]))

  def testPaddingsMaximum(self):
    with test_util.use_gpu():
      with self.assertRaises(Exception):
        array_ops.pad(constant_op.constant(
            [1], shape=[2]),
                      constant_op.constant(
                          [2, 0], shape=[1, 2]),
                      mode="REFLECT").eval()
      with self.assertRaises(Exception):
        array_ops.pad(constant_op.constant(
            [1], shape=[2]),
                      constant_op.constant(
                          [0, 3], shape=[1, 2]),
                      mode="SYMMETRIC").eval()

  def testInvalid(self):
    with self.cached_session():
      x = [[1, 2, 3], [4, 5, 6]]
      with self.assertRaisesRegex(
          ValueError,
          "Value of argument `mode` expected to be .* Received `mode` = WEIRD"):
        self.evaluate(array_ops.pad(x, [[1, 0], [2, 1]], mode="weird"))

  def testPaddingTypes(self):
    paddings = [[1, 0], [2, 0]]
    inputs = np.random.rand(2, 5).astype(np.float32)
    for mode in ("CONSTANT", "REFLECT", "SYMMETRIC", "CIRCULAR", "EDGE",
                 "reflect", "symmetric", "constant", "circular", "edge"):
      for paddings_dtype in [dtypes.int32, dtypes.int64]:
        np_val = self._npPad(inputs,
                             paddings,
                             mode=mode,
                             constant_values=0)

        with test_util.use_gpu():
          tf_val = array_ops.pad(
              inputs,
              constant_op.constant(paddings, paddings_dtype),
              mode=mode,
              constant_values=0)
          out = self.evaluate(tf_val)

        self.assertAllEqual(np_val, out)
        self.assertShapeEqual(np_val, tf_val)

        if mode.upper() != "REFLECT":
          with ops.Graph().as_default():
            self._testGradient(
                inputs,
                paddings,
                mode=mode,
                constant_values=0,
                paddings_dtype=paddings_dtype)

  def testQuantizedTypes(self):
    for t in [self._qint8, self._quint8, self._qint32]:
      self._testAll(
          np.random.randint(-100, 100, (4, 4, 3)).astype(t),
          [[1, 0], [2, 3], [0, 2]], 0)
      self._testAll(
          np.random.randint(-100, 100, (4, 2, 1, 3)).astype(t),
          [[0, 0], [0, 0], [0, 0], [0, 0]],
          np.array(123).astype(t))

  def testIntTypes(self):
    # TODO(touts): Figure out why the padding tests do not work on GPU
    # for int types and rank > 2.
    for t in [np.int8, np.uint8, np.int32, np.int64]:
      self._testAll(
          np.random.randint(-100, 100, (4, 4, 3)).astype(t),
          [[1, 0], [2, 3], [0, 2]], 0)
      self._testAll(
          np.random.randint(-100, 100, (4, 2, 1, 3)).astype(t),
          [[0, 0], [0, 0], [0, 0], [0, 0]], -123)

  def testFloatTypes(self):
    for t in [
        np.float16, np.float32, np.float64, dtypes.bfloat16.as_numpy_dtype
    ]:
      self._testAll(np.random.rand(2, 5).astype(t), [[1, 0], [2, 0]], 0.0)
      self._testAll(
          np.random.rand(2, 3, 4).astype(t), [[0, 0], [0, 0], [0, 0]], -12.34)
      self._testAll(
          np.random.rand(1, 3, 4).astype(t), [[0, 0], [1, 1], [2, 2]], 1.41)

  def testBoundaryPadValues(self):
    t = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    paddings = [[1, 1], [2, 2]]
    expected = {
        "CIRCULAR": [[5, 6, 4, 5, 6, 4, 5],
                     [2, 3, 1, 2, 3, 1, 2],
                     [5, 6, 4, 5, 6, 4, 5],
                     [2, 3, 1, 2, 3, 1, 2]],
        "EDGE": [[1, 1, 1, 2, 3, 3, 3],
                 [1, 1, 1, 2, 3, 3, 3],
                 [4, 4, 4, 5, 6, 6, 6],
                 [4, 4, 4, 5, 6, 6, 6]],
    }
    for mode, want in expected.items():
      for use_gpu in [True, False]:
        with test_util.device(use_gpu=use_gpu):
          self.assertAllEqual(
              want, self.evaluate(array_ops.pad(t, paddings, mode=mode)))

  def testBoundaryPadFullWrapAndLargeEdge(self):
    # CIRCULAR allows padding equal to the dimension size; EDGE allows padding
    # larger than the dimension size.
    for t in [np.float32, np.float16, np.int32]:
      x = np.random.randint(-100, 100, (3, 2, 4)).astype(t)
      self._testPad(x, [[3, 3], [2, 1], [4, 0]], "CIRCULAR", 0)
      self._testPad(x, [[7, 5], [0, 9], [6, 6]], "EDGE", 0)
    x = np.random.rand(2, 3).astype(np.float32)
    self._testGradient(x, [[2, 2], [3, 1]], "CIRCULAR", 0)
    self._testGradient(x, [[5, 4], [0, 7]], "EDGE", 0)
    # Rank 5 with int64 paddings.
    x = np.random.rand(2, 1, 2, 3, 2).astype(np.float32)
    self._testGradient(
        x, [[1, 2], [0, 3], [2, 0], [3, 3], [1, 1]],
        "EDGE", 0, paddings_dtype=dtypes.int64)
    self._testGradient(
        x, [[1, 2], [1, 0], [2, 0], [3, 3], [1, 1]],
        "CIRCULAR", 0, paddings_dtype=dtypes.int64)

  def testBoundaryPadSecondOrderGradient(self):
    # The gradient of BoundaryPadGrad is BoundaryPad. `x` is the padded
    # tensor, so its unpadded shape here is [4, 6] (CIRCULAR) / [4, 3] (EDGE).
    x = np.random.rand(9, 11).astype(np.float32)
    for mode, paddings in [("CIRCULAR", [[2, 3], [4, 1]]),
                           ("EDGE", [[5, 0], [2, 6]])]:
      def pad_grad(x, mode=mode, paddings=paddings):
        return gen_array_ops.boundary_pad_grad(x, paddings, mode=mode)
      jacob_t, jacob_n = gradient_checker_v2.compute_gradient(pad_grad, [x])
      self.assertAllClose(jacob_t, jacob_n, rtol=1e-4, atol=1e-4)

  def testBoundaryPadXlaMatchesKernel(self):
    # The XLA lowering (jit_compile) must agree with the TF kernels for the
    # forward op and its gradient.
    def pad_and_grad(x, paddings, mode):
      with backprop.GradientTape() as tape:
        tape.watch(x)
        y = array_ops.pad(x, paddings, mode=mode)
        # Weight each output so every padded value contributes distinctly.
        w = math_ops.cast(
            math_ops.range(array_ops.size(y)), y.dtype) % 7.0 + 1.0
        loss = math_ops.reduce_sum(
            y * array_ops.reshape(w, array_ops.shape(y)))
      return y, tape.gradient(loss, x)

    xla_pad_and_grad = def_function.function(
        pad_and_grad, jit_compile=True)
    cases = [
        ("CIRCULAR", (3, 4, 5), [[3, 0], [1, 4], [2, 2]]),
        ("EDGE", (3, 4, 5), [[6, 0], [1, 9], [2, 2]]),
        ("CIRCULAR", (2, 1, 3, 2, 4), [[1, 2], [1, 1], [0, 3], [2, 0], [4, 4]]),
        ("EDGE", (2, 1, 3, 2, 4), [[1, 2], [3, 3], [0, 5], [2, 0], [4, 7]]),
    ]
    for use_gpu in [True, False]:
      with test_util.device(use_gpu=use_gpu):
        for dtype in [np.float32, np.float16, dtypes.bfloat16.as_numpy_dtype]:
          for mode, shape, paddings in cases:
            x = constant_op.constant(np.random.rand(*shape).astype(dtype))
            want_y, want_g = self.evaluate(pad_and_grad(x, paddings, mode))
            got_y, got_g = self.evaluate(xla_pad_and_grad(x, paddings, mode))
            self.assertAllEqual(want_y, got_y)
            tol = 1e-5 if dtype == np.float32 else 5e-2
            self.assertAllClose(want_g, got_g, rtol=tol, atol=tol)

  def testBoundaryPadInvalidPaddings(self):
    x = np.ones((2, 3), dtype=np.float32)
    for use_gpu in [True, False]:
      with test_util.device(use_gpu=use_gpu):
        with self.assertRaisesRegex(
            (ValueError, errors.InvalidArgumentError),
            "no greater than the dimension size"):
          self.evaluate(array_ops.pad(x, [[0, 0], [4, 0]], mode="CIRCULAR"))
        with self.assertRaisesRegex(
            (ValueError, errors.InvalidArgumentError), "non-negative"):
          self.evaluate(array_ops.pad(x, [[0, -1], [0, 0]], mode="EDGE"))
        with self.assertRaisesRegex(
            (ValueError, errors.InvalidArgumentError),
            "cannot pad an empty dimension"):
          self.evaluate(
              array_ops.pad(
                  np.ones((0, 3), np.float32), [[1, 0], [0, 0]], mode="EDGE"))

  def testEmptyTensor(self):
    for t in [
        np.float16, np.float32, np.float64, dtypes.bfloat16.as_numpy_dtype
    ]:
      self._testAll(np.random.rand(0, 3, 4).astype(t),
                    [[0, 0], [2, 1], [2, 3]], 0.0)

  def testComplexTypes(self):
    for t in [np.complex64, np.complex128]:
      x = np.random.rand(2, 5).astype(t)
      self._testAll(x + 1j * x, [[1, 0], [2, 0]], 1234.0 - 1234.0j)
      x = np.random.rand(3, 2, 1, 1).astype(t)
      self._testAll(x + 1j * x, [[0, 0], [0, 0], [0, 0], [0, 0]], 0 + 0j)

  def testString(self):
    # Numpy does not support padding strings so we compare padding manually.
    x = ops.convert_to_tensor([["Hello", "World"],
                               ["Goodnight", "Moon"]])

    constant = array_ops.pad(x, [[1, 0], [0, 1]], mode="CONSTANT",
                             constant_values="PAD")
    reflect = array_ops.pad(x, [[1, 0], [0, 1]], mode="REFLECT",
                            constant_values="PAD")
    symmetric = array_ops.pad(x, [[1, 0], [0, 1]], mode="SYMMETRIC",
                              constant_values="PAD")
    with test_util.use_gpu():
      self.assertAllEqual(
          [[b"PAD", b"PAD", b"PAD"], [b"Hello", b"World", b"PAD"],
           [b"Goodnight", b"Moon", b"PAD"]], self.evaluate(constant))
      self.assertAllEqual([[b"Goodnight", b"Moon", b"Goodnight"],
                           [b"Hello", b"World", b"Hello"],
                           [b"Goodnight", b"Moon", b"Goodnight"]],
                          self.evaluate(reflect))
      self.assertAllEqual(
          [[b"Hello", b"World", b"World"], [b"Hello", b"World", b"World"],
           [b"Goodnight", b"Moon", b"Moon"]], self.evaluate(symmetric))

  def testShapeFunctionEdgeCases(self):
    # Shape function requires placeholders and a graph
    with ops.Graph().as_default():
      # Unknown paddings shape.
      inp = constant_op.constant(0.0, shape=[4, 4, 4, 4])
      padded = array_ops.pad(inp, array_ops.placeholder(dtypes.int32))
      self.assertEqual([None, None, None, None], padded.get_shape().as_list())

      # Unknown input shape.
      inp = array_ops.placeholder(dtypes.float32)
      padded = array_ops.pad(inp, [[2, 2], [2, 2]])
      self.assertEqual([None, None], padded.get_shape().as_list())

      # Unknown input and paddings shape.
      inp = array_ops.placeholder(dtypes.float32)
      padded = array_ops.pad(inp, array_ops.placeholder(dtypes.int32))
      self.assertAllEqual(None, padded.get_shape().ndims)

  def testPartialShapeInformation(self):
    # Partial shapes requires placeholders and a graph
    with ops.Graph().as_default():
      unknown = array_ops.placeholder(dtypes.int32)

      # Known input shape, partial unknown padding (one dimension).
      inp = constant_op.constant(0.0, shape=[4, 4])
      padded = array_ops.pad(inp, [[1, 2], unknown])
      self.assertEqual([7, None], padded.get_shape().as_list())

      # Known input shape, partial unknown padding (begin).
      inp = constant_op.constant(0.0, shape=[4, 4])
      padded = array_ops.pad(inp, [[unknown, 0], [1, 2]])
      self.assertEqual([None, 7], padded.get_shape().as_list())

      # Known input shape, partial unknown padding (end).
      inp = constant_op.constant(0.0, shape=[4, 4])
      padded = array_ops.pad(inp, [[1, 2], [0, unknown]])
      self.assertEqual([7, None], padded.get_shape().as_list())

      # Unknown input shape, partial unknown padding (one dimension).
      padded = array_ops.pad(unknown, [[1, 2], unknown])
      self.assertEqual([None, None], padded.get_shape().as_list())

      # Unknown input shape (rank known), partial unknown padding (one dim).
      rank_known = array_ops.placeholder(dtypes.int32)
      rank_known.set_shape([None, None])
      padded = array_ops.pad(rank_known, [[1, 2], unknown])
      self.assertEqual([None, None], padded.get_shape().as_list())

      # Known input shape, partial unknown padding (begin), with constant begin.
      inp = constant_op.constant(0.0, shape=[4, 4])
      padded = array_ops.pad(
          inp, [[constant_op.constant(1, shape=[]), 2], [0, unknown]])
      self.assertEqual([7, None], padded.get_shape().as_list())

      # Known input shape, partial unknown padding (begin), with constant dim.
      inp = constant_op.constant(0.0, shape=[4, 4])
      padded = array_ops.pad(inp,
                             [constant_op.constant(1, shape=[2]), [0, unknown]])
      self.assertEqual([6, None], padded.get_shape().as_list())

      # Zero padding on a known dimension.
      inp = array_ops.placeholder(dtypes.int32, [None, None, 20])
      padded = array_ops.pad(inp, [[0, 0], [0, unknown], [0, 0]])
      self.assertEqual([None, None, 20], padded.get_shape().as_list())

  def testScalars(self):
    paddings = np.zeros((0, 2), dtype=np.int32)
    inp = np.asarray(7)
    with test_util.use_gpu():
      tf_val = array_ops.pad(inp, paddings)
      out = self.evaluate(tf_val)
    self.assertAllEqual(inp, out)
    self.assertShapeEqual(inp, tf_val)

  def testPadTypes(self):
    for dtype in [dtypes.int32, dtypes.int64]:
      paddings = np.zeros((0, 2))
      inp = np.asarray(7)
      with self.cached_session():
        tf_val = array_ops.pad(inp, constant_op.constant(paddings, dtype=dtype))
        out = self.evaluate(tf_val)
      self.assertAllEqual(inp, out)
      self.assertShapeEqual(inp, tf_val)

  def testCollapseAdjacentNonPaddedDimensions(self):
    # pyformat: disable
    paddings_values = [[[0, 0], [0, 0], [0, 0], [0, 1]],
                       [[0, 0], [2, 3], [0, 0], [0, 0]],
                       [[0, 0], [0, 0], [0, 0], [0, 0]]]
    # pyformat: enable
    for paddings_value in paddings_values:
      for dtype in [dtypes.float32, dtypes.int32]:
        inp = constant_op.constant(1, shape=[8, 28, 28, 3], dtype=dtype)
        paddings = constant_op.constant(paddings_value, dtype=dtypes.int32)
        padded = array_ops.pad(inp, paddings)
        middle = array_ops.slice(padded, [row[0] for row in paddings_value],
                                 [dim.value for dim in inp.shape.dims])
        left = array_ops.slice(padded, [0, 0, 0, 0],
                               [row[0] for row in paddings_value])
        right = array_ops.slice(
            padded,
            [paddings_value[i][0] + inp.shape.dims[i].value for i in range(4)],
            [-1, -1, -1, -1])
        with self.cached_session():
          self.assertAllEqual(inp, self.evaluate(middle))
          self.assertAllEqual(
              np.zeros([row[0] for row in paddings_value]), self.evaluate(left))
          self.assertAllEqual(
              np.zeros([row[1] for row in paddings_value]),
              self.evaluate(right))


if __name__ == "__main__":
  test.main()
