# Copyright 2023 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for unique ops."""

import numpy as np

from tensorflow.compiler.tests import xla_test
from tensorflow.python.eager import def_function
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import gen_array_ops
from tensorflow.python.platform import googletest


class UniqueTest(xla_test.XLATestCase):

  def testNegativeAxis(self):
    """Verifies that an axis with negative index is converted to positive."""
    with self.session() as session:
      with self.test_scope():
        px = array_ops.placeholder(dtypes.float32, [2, 1, 1], name="x")
        axis = constant_op.constant([-1], dtype=dtypes.int32)
        output = gen_array_ops.unique_v2(px, axis)
      result = session.run(
          output, {px: np.array([[[-2.0]], [[10.0]]], dtype=np.float32)}
      )
      self.assertAllEqual(
          result.y, np.array([[[-2.0]], [[10.0]]], dtype=np.float32)
      )
      self.assertAllEqual(result.idx, np.array([0], dtype=np.int32))

  def testUniqueWithCountsBasic(self):
    for value_dtype in (dtypes.int32, dtypes.float32):
      for out_idx in (dtypes.int32, dtypes.int64):
        with self.session() as session:
          with self.device_scope():

            @def_function.function(jit_compile=True)
            def compiled(x):
              return array_ops.unique_with_counts(x, out_idx=out_idx)  # pylint: disable=cell-var-from-loop

            px = array_ops.placeholder(value_dtype, [6], name="x")
            y, idx, count = compiled(px)
          vals = np.array([3, 1, 3, 2, 1, 3], dtype=value_dtype.as_numpy_dtype)
          out_y, out_idx_val, out_count = session.run(
              (y, idx, count), {px: vals}
          )
          idx_np = out_idx.as_numpy_dtype
          self.assertAllEqual(
              out_y, np.array([3, 1, 2], dtype=value_dtype.as_numpy_dtype)
          )
          self.assertEqual(out_idx_val.dtype, idx_np)
          self.assertEqual(out_count.dtype, idx_np)
          self.assertAllEqual(
              out_idx_val, np.array([0, 1, 0, 2, 1, 0], dtype=idx_np)
          )
          self.assertAllEqual(out_count, np.array([3, 2, 1], dtype=idx_np))

  def testUniqueWithCountsEdgeCases(self):
    cases = [
        ([], [], [], []),
        ([7], [7], [0], [1]),
        ([5, 5, 5], [5], [0, 0, 0], [3]),
        ([4, 2, 9], [4, 2, 9], [0, 1, 2], [1, 1, 1]),
    ]
    for out_idx in (dtypes.int32, dtypes.int64):
      idx_np = out_idx.as_numpy_dtype
      for raw_x, exp_y, exp_idx, exp_count in cases:
        with self.session() as session:
          with self.device_scope():

            @def_function.function(jit_compile=True)
            def compiled(x):
              return array_ops.unique_with_counts(x, out_idx=out_idx)  # pylint: disable=cell-var-from-loop

            px = array_ops.placeholder(dtypes.int32, [len(raw_x)], name="x")
            y, idx, count = compiled(px)
          out_y, out_idx_val, out_count = session.run(
              (y, idx, count), {px: np.array(raw_x, dtype=np.int32)}
          )
          self.assertEqual(out_idx_val.dtype, idx_np)
          self.assertEqual(out_count.dtype, idx_np)
          self.assertAllEqual(out_y, np.array(exp_y, dtype=np.int32))
          self.assertAllEqual(out_idx_val, np.array(exp_idx, dtype=idx_np))
          self.assertAllEqual(out_count, np.array(exp_count, dtype=idx_np))

  def testUniqueWithCountsV2Axis(self):
    # Empty axis on 1D input.
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_1d(x):
          return gen_array_ops.unique_with_counts_v2(
              x, constant_op.constant([], dtype=dtypes.int32)
          )

        px = array_ops.placeholder(dtypes.int32, [4], name="x")
        outputs = compiled_1d(px)
      out_y, out_idx, out_count = session.run(
          outputs, {px: np.array([2, 1, 2, 2], dtype=np.int32)}
      )
      self.assertAllEqual(out_y, np.array([2, 1], dtype=np.int32))
      self.assertAllEqual(out_idx, np.array([0, 1, 0, 0], dtype=np.int32))
      self.assertAllEqual(out_count, np.array([3, 1], dtype=np.int32))

    # Axis 0 on 2D input, including empty leading and inner dimensions.
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_axis0(x):
          return gen_array_ops.unique_with_counts_v2(
              x, constant_op.constant([0], dtype=dtypes.int32)
          )

        px = array_ops.placeholder(dtypes.int32, [4, 2], name="x")
        outputs = compiled_axis0(px)
      vals = np.array([[1, 2], [3, 4], [1, 2], [1, 2]], dtype=np.int32)
      out_y, out_idx, out_count = session.run(outputs, {px: vals})
      self.assertAllEqual(out_y, np.array([[1, 2], [3, 4]], dtype=np.int32))
      self.assertAllEqual(out_idx, np.array([0, 1, 0, 0], dtype=np.int32))
      self.assertAllEqual(out_count, np.array([3, 1], dtype=np.int32))

    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_empty_lead(x):
          return gen_array_ops.unique_with_counts_v2(
              x,
              constant_op.constant([0], dtype=dtypes.int32),
              out_idx=dtypes.int64,
          )

        px = array_ops.placeholder(dtypes.int32, [0, 2], name="x")
        outputs = compiled_empty_lead(px)
      out_y, out_idx, out_count = session.run(
          outputs, {px: np.zeros([0, 2], dtype=np.int32)}
      )
      self.assertEqual(out_y.shape, (0, 2))
      self.assertEqual(out_idx.dtype, np.int64)
      self.assertEqual(out_count.dtype, np.int64)
      self.assertAllEqual(out_idx, np.array([], dtype=np.int64))
      self.assertAllEqual(out_count, np.array([], dtype=np.int64))

    empty_inner_cases = (([3, 0], 0, (1, 0)), ([0, 3], 1, (0, 1)))
    for shape, axis, exp_shape in empty_inner_cases:
      for out_idx in (dtypes.int32, dtypes.int64):
        idx_np = out_idx.as_numpy_dtype
        with self.session() as session:
          with self.device_scope():

            @def_function.function(jit_compile=True)
            def compiled_empty_inner(x):
              # pylint: disable=cell-var-from-loop
              axis_t = constant_op.constant([axis], dtype=dtypes.int32)
              return gen_array_ops.unique_with_counts_v2(
                  x, axis_t, out_idx=out_idx
              )
              # pylint: enable=cell-var-from-loop

            px = array_ops.placeholder(dtypes.int32, shape, name="x")
            outputs = compiled_empty_inner(px)
          out_y, out_idx_val, out_count = session.run(
              outputs, {px: np.zeros(shape, dtype=np.int32)}
          )
          self.assertEqual(out_y.shape, exp_shape)
          self.assertEqual(out_idx_val.dtype, idx_np)
          self.assertEqual(out_count.dtype, idx_np)
          self.assertAllEqual(out_idx_val, np.array([0, 0, 0], dtype=idx_np))
          self.assertAllEqual(out_count, np.array([3], dtype=idx_np))

    for axis in (1, -1):
      with self.session() as session:
        with self.device_scope():

          @def_function.function(jit_compile=True)
          def compiled_axis(x):
            return gen_array_ops.unique_with_counts_v2(
                x, constant_op.constant([axis], dtype=dtypes.int32)  # pylint: disable=cell-var-from-loop
            )

          px = array_ops.placeholder(dtypes.int32, [2, 3], name="x")
          outputs = compiled_axis(px)
        vals = np.array([[1, 2, 1], [3, 4, 3]], dtype=np.int32)
        out_y, out_idx, out_count = session.run(outputs, {px: vals})
        self.assertAllEqual(out_y, np.array([[1, 2], [3, 4]], dtype=np.int32))
        self.assertAllEqual(out_idx, np.array([0, 1, 0], dtype=np.int32))
        self.assertAllEqual(out_count, np.array([2, 1], dtype=np.int32))

  def testUniqueWithCountsSignedZero(self):
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_1d(x):
          return array_ops.unique_with_counts(x)

        px = array_ops.placeholder(dtypes.float32, [3], name="x")
        outputs = compiled_1d(px)
      y, idx, count = session.run(
          outputs, {px: np.array([0.0, 1.0, -0.0], dtype=np.float32)}
      )
      self.assertAllEqual(y, np.array([0.0, 1.0], dtype=np.float32))
      self.assertFalse(np.signbit(y[0]))
      self.assertAllEqual(idx, np.array([0, 1, 0], dtype=np.int32))
      self.assertAllEqual(count, np.array([2, 1], dtype=np.int32))

      y_neg, idx_neg, count_neg = session.run(
          outputs, {px: np.array([-0.0, 1.0, 0.0], dtype=np.float32)}
      )
      self.assertAllEqual(y_neg, np.array([-0.0, 1.0], dtype=np.float32))
      self.assertTrue(np.signbit(y_neg[0]))
      self.assertAllEqual(idx_neg, np.array([0, 1, 0], dtype=np.int32))
      self.assertAllEqual(count_neg, np.array([2, 1], dtype=np.int32))

    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_2d(x):
          return gen_array_ops.unique_with_counts_v2(
              x, constant_op.constant([0], dtype=dtypes.int32)
          )

        px = array_ops.placeholder(dtypes.float32, [3, 2], name="x")
        outputs = compiled_2d(px)
      vals = np.array([[0.0, 1.0], [-0.0, 2.0], [-0.0, 1.0]], dtype=np.float32)
      out_y, out_idx, out_count = session.run(outputs, {px: vals})
      self.assertAllEqual(
          out_y, np.array([[0.0, 1.0], [-0.0, 2.0]], dtype=np.float32)
      )
      self.assertFalse(np.signbit(out_y[0, 0]))
      self.assertTrue(np.signbit(out_y[1, 0]))
      self.assertAllEqual(out_idx, np.array([0, 1, 0], dtype=np.int32))
      self.assertAllEqual(out_count, np.array([2, 1], dtype=np.int32))

  def testUniqueWithCountsNaN(self):
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_1d(x):
          return array_ops.unique_with_counts(x)

        px = array_ops.placeholder(dtypes.float32, [5], name="x")
        outputs = compiled_1d(px)
      vals = np.array([0.0, 1.0, np.nan, -0.0, np.nan], dtype=np.float32)
      y, idx, count = session.run(outputs, {px: vals})
      self.assertEqual(y.shape, (4,))
      self.assertAllEqual(y[:2], np.array([0.0, 1.0], dtype=np.float32))
      self.assertFalse(np.signbit(y[0]))
      self.assertTrue(np.isnan(y[2]))
      self.assertTrue(np.isnan(y[3]))
      self.assertAllEqual(idx, np.array([0, 1, 2, 0, 3], dtype=np.int32))
      self.assertAllEqual(count, np.array([2, 1, 1, 1], dtype=np.int32))

    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_2d(x):
          return gen_array_ops.unique_with_counts_v2(
              x, constant_op.constant([0], dtype=dtypes.int32)
          )

        px = array_ops.placeholder(dtypes.float32, [3, 2], name="x")
        outputs = compiled_2d(px)
      vals = np.array(
          [[0.0, np.nan], [-0.0, np.nan], [1.0, 2.0]], dtype=np.float32
      )
      out_y, out_idx, out_count = session.run(outputs, {px: vals})
      self.assertEqual(out_y.shape, (3, 2))
      self.assertEqual(out_y[0, 0], 0.0)
      self.assertFalse(np.signbit(out_y[0, 0]))
      self.assertEqual(out_y[1, 0], -0.0)
      self.assertTrue(np.signbit(out_y[1, 0]))
      self.assertTrue(np.isnan(out_y[0, 1]))
      self.assertTrue(np.isnan(out_y[1, 1]))
      self.assertAllEqual(out_y[2], np.array([1.0, 2.0], dtype=np.float32))
      self.assertAllEqual(out_idx, np.array([0, 1, 2], dtype=np.int32))
      self.assertAllEqual(out_count, np.array([1, 1, 1], dtype=np.int32))

  def testUniqueWithCountsAdditionalDtypes(self):
    for value_dtype in (dtypes.uint8, dtypes.float16, dtypes.bfloat16):
      with self.session() as session:
        with self.device_scope():

          @def_function.function(jit_compile=True)
          def compiled(x):
            return array_ops.unique_with_counts(x)

          px = array_ops.placeholder(value_dtype, [4], name="x")
          outputs = compiled(px)
        np_dtype = value_dtype.as_numpy_dtype
        y, idx, count = session.run(
            outputs, {px: np.array([2, 1, 2, 2], dtype=np_dtype)}
        )
        self.assertAllEqual(y, np.array([2, 1], dtype=np_dtype))
        self.assertAllEqual(idx, np.array([0, 1, 0, 0], dtype=np.int32))
        self.assertAllEqual(count, np.array([3, 1], dtype=np.int32))

    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled_bool(x):
          return array_ops.unique_with_counts(x)

        px = array_ops.placeholder(dtypes.bool, [3], name="x")
        outputs = compiled_bool(px)
      y, idx, count = session.run(
          outputs, {px: np.array([True, False, True], dtype=np.bool_)}
      )
      self.assertAllEqual(y, np.array([True, False], dtype=np.bool_))
      self.assertAllEqual(idx, np.array([0, 1, 0], dtype=np.int32))
      self.assertAllEqual(count, np.array([2, 1], dtype=np.int32))

  def testUniqueWithCountsRejectsAxisExceedingInt32Max(self):
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled(x):
          return gen_array_ops.unique_with_counts_v2(
              x, constant_op.constant([0], dtype=dtypes.int64)
          )[0]

        shape = [1 << 31, 0]
        px = array_ops.placeholder(dtypes.int32, shape, name="x")
        with self.assertRaisesRegex(
            errors.InvalidArgumentError,
            "axis dimension must be at most int32 max",
        ):
          session.run(compiled(px), {px: np.zeros(shape, dtype=np.int32)})

  def testUniqueWithCountsRejectsTooManyKeys(self):
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled(x):
          rows = gen_array_ops.broadcast_to(x, [1, 1 << 30])
          return gen_array_ops.unique_with_counts_v2(
              rows, constant_op.constant([0], dtype=dtypes.int32)
          )[2]

        px = array_ops.placeholder(dtypes.int32, [], name="x")
        counts = compiled(px)
      with self.assertRaisesRegex(
          errors.InvalidArgumentError, "too many sort comparator parameters"
      ):
        session.run(counts, {px: np.int32(1)})

  def testUniqueWithCountsRejectsDynamicShape(self):
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled(x):
          return array_ops.unique_with_counts(array_ops.boolean_mask(x, x > 0))

        px = array_ops.placeholder(dtypes.int32, [6], name="x")
        with self.assertRaisesRegex(
            errors.UnimplementedError, "dynamic shapes"
        ):
          session.run(
              compiled(px),
              {px: np.array([3, -1, 3, 2, -1, 3], dtype=np.int32)},
          )

  def testUniqueWithCountsRejectsRankTwo(self):
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled(x):
          return gen_array_ops.unique_with_counts(x)

        px = array_ops.placeholder(dtypes.int32, [2, 2], name="x")
        with self.assertRaisesRegex(errors.InvalidArgumentError, "1D vector"):
          session.run(
              compiled(px), {px: np.array([[1, 2], [3, 4]], dtype=np.int32)}
          )

  def testUniqueWithCountsV2EmptyAxisRejectsRankTwo(self):
    with self.session() as session:
      with self.device_scope():

        @def_function.function(jit_compile=True)
        def compiled(x):
          return gen_array_ops.unique_with_counts_v2(
              x, constant_op.constant([], dtype=dtypes.int32)
          )

        px = array_ops.placeholder(dtypes.int32, None, name="x")
        outputs = compiled(px)
      with self.assertRaisesRegex(
          errors.InvalidArgumentError, "unique expects a 1D vector"
      ):
        session.run(outputs, {px: np.array([[1, 2], [3, 4]], dtype=np.int32)})


if __name__ == "__main__":
  googletest.main()
