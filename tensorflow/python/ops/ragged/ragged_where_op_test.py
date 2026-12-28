# Copyright 2018 The TensorFlow Authors. All Rights Reserved.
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
"""Tests for ragged_array_ops.where."""

from absl.testing import parameterized
import numpy as np

from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors
from tensorflow.python.framework import test_util
from tensorflow.python.ops.ragged import ragged_factory_ops
from tensorflow.python.ops.ragged import ragged_tensor
from tensorflow.python.ops.ragged import ragged_where_op
from tensorflow.python.platform import googletest


@test_util.run_all_in_graph_and_eager_modes
class RaggedWhereV1OpTest(test_util.TensorFlowTestCase, parameterized.TestCase):

  @parameterized.parameters([
      #=========================================================================
      # Docstring Examples
      #=========================================================================
      dict(  # shape=[D1, (D2)]
          condition=ragged_factory_ops.constant_value(
              [[True, False, True], [False, True]]),
          expected=[[0, 0], [0, 2], [1, 1]]),
      dict(  # shape=[D1, (D2)]
          condition=ragged_factory_ops.constant_value(
              [[True, False, True], [False, True]]),
          x=ragged_factory_ops.constant_value(
              [['A', 'B', 'C'], ['D', 'E']]),
          y=ragged_factory_ops.constant_value(
              [['a', 'b', 'c'], ['d', 'e']]),
          expected=ragged_factory_ops.constant_value(
              [[b'A', b'b', b'C'], [b'd', b'E']])),
      dict(  # shape=[D1, (D2)]
          condition=ragged_factory_ops.constant_value([True, False]),
          x=ragged_factory_ops.constant_value([['A', 'B', 'C'], ['D', 'E']]),
          y=ragged_factory_ops.constant_value([['a', 'b', 'c'], ['d', 'e']]),
          expected=ragged_factory_ops.constant_value(
              [[b'A', b'B', b'C'], [b'd', b'e']])),
      #=========================================================================
      # Coordinate-retrieval mode
      #=========================================================================
      dict(  # shape=[D1]
          condition=[True, False, True, False, True],
          expected=[[0], [2], [4]]),
      dict(  # shape=[D1, D2]
          condition=[[True, False], [False, True]],
          expected=[[0, 0], [1, 1]]),
      dict(  # shape=[D1, (D2)]
          condition=ragged_factory_ops.constant_value(
              [[True, False, True], [False, True]]),
          expected=[[0, 0], [0, 2], [1, 1]]),
      dict(  # shape=[D1, (D2), (D3)]
          condition=ragged_factory_ops.constant_value([
              [[True, False, True], [False, True]],
              [[True], [], [False], [False, True, False]]
          ]),
          expected=[[0, 0, 0], [0, 0, 2], [0, 1, 1],
                    [1, 0, 0], [1, 3, 1]]),
      dict(  # shape=[D1, (D2), D3]
          condition=ragged_factory_ops.constant_value([
              [[True, False], [False, True]],
              [[True, False], [False, False], [True, False], [False, True]]
          ], ragged_rank=1),
          expected=[[0, 0, 0], [0, 1, 1],
                    [1, 0, 0], [1, 2, 0], [1, 3, 1]]),
      dict(  # shape=[D1, (D2), (D3), (D4)]
          condition=ragged_factory_ops.constant_value([
              [[[], [True]]],
              [[[True, False, True], [False, True]],
               [[True], [], [False], [False, True, False]]]
          ]),
          expected=[[0, 0, 1, 0],
                    [1, 0, 0, 0], [1, 0, 0, 2], [1, 0, 1, 1],
                    [1, 1, 0, 0], [1, 1, 3, 1]]),

      #=========================================================================
      # Elementwise value-selection mode
      #=========================================================================
      dict(  # shape=[]
          condition=True, x='A', y='a', expected=b'A'),
      dict(  # shape=[]
          condition=False, x='A', y='a', expected=b'a'),
      dict(  # shape=[D1]
          condition=[True, False, True],
          x=['A', 'B', 'C'],
          y=['a', 'b', 'c'],
          expected=[b'A', b'b', b'C']),
      dict(  # shape=[D1, D2]
          condition=[[True, False], [False, True]],
          x=[['A', 'B'], ['D', 'E']],
          y=[['a', 'b'], ['d', 'e']],
          expected=[[b'A', b'b'], [b'd', b'E']]),
      dict(  # shape=[D1, (D2)]
          condition=ragged_factory_ops.constant_value(
              [[True, False, True], [False, True]]),
          x=ragged_factory_ops.constant_value([['A', 'B', 'C'], ['D', 'E']]),
          y=ragged_factory_ops.constant_value([['a', 'b', 'c'], ['d', 'e']]),
          expected=ragged_factory_ops.constant_value(
              [[b'A', b'b', b'C'], [b'd', b'E']])),
      dict(  # shape=[D1, (D2), D3]
          condition=ragged_factory_ops.constant_value([
              [[True, False], [False, True]],
              [[True, False], [False, False], [True, False], [False, True]]
          ], ragged_rank=1),
          x=ragged_factory_ops.constant_value([
              [['A', 'B'], ['C', 'D']],
              [['E', 'F'], ['G', 'H'], ['I', 'J'], ['K', 'L']]
          ], ragged_rank=1),
          y=ragged_factory_ops.constant_value([
              [['a', 'b'], ['c', 'd']],
              [['e', 'f'], ['g', 'h'], ['i', 'j'], ['k', 'l']]
          ], ragged_rank=1),
          expected=ragged_factory_ops.constant_value([
              [[b'A', b'b'], [b'c', b'D']],
              [[b'E', b'f'], [b'g', b'h'], [b'I', b'j'], [b'k', b'L']]
          ], ragged_rank=1)),
      dict(  # shape=[D1, (D2), (D3), (D4)]
          condition=ragged_factory_ops.constant_value([
              [[[], [True]]],
              [[[True, False, True], [False, True]],
               [[True], [], [False], [False, True, False]]]
          ]),
          x=ragged_factory_ops.constant_value([
              [[[], ['A']]],
              [[['B', 'C', 'D'], ['E', 'F']],
               [['G'], [], ['H'], ['I', 'J', 'K']]]
          ]),
          y=ragged_factory_ops.constant_value([
              [[[], ['a']]],
              [[['b', 'c', 'd'], ['e', 'f']],
               [['g'], [], ['h'], ['i', 'j', 'k']]]
          ]),
          expected=ragged_factory_ops.constant_value([
              [[[], [b'A']]],
              [[[b'B', b'c', b'D'], [b'e', b'F']],
               [[b'G'], [], [b'h'], [b'i', b'J', b'k']]]
          ])),

      #=========================================================================
      # Elementwise row-selection mode
      #=========================================================================
      dict(  # x.shape=[D1, D2], y.shape=[D1, D2]
          condition=[True, False, True],
          x=[['A', 'B'], ['C', 'D'], ['E', 'F']],
          y=[['a', 'b'], ['c', 'd'], ['e', 'f']],
          expected=[[b'A', b'B'], [b'c', b'd'], [b'E', b'F']]),
      dict(  # x.shape=[D1, D2], y.shape=[D1, (D2)]
          condition=[True, False, True],
          x=[['A', 'B'], ['C', 'D'], ['E', 'F']],
          y=ragged_factory_ops.constant_value(
              [['a', 'b'], ['c'], ['d', 'e']]),
          expected=ragged_factory_ops.constant_value(
              [[b'A', b'B'], [b'c'], [b'E', b'F']])),
      dict(  # x.shape=[D1, (D2)], y.shape=[D1, (D2)]
          condition=[True, False, True],
          x=ragged_factory_ops.constant_value(
              [['A', 'B', 'C'], ['D', 'E'], ['F', 'G']]),
          y=ragged_factory_ops.constant_value(
              [['a', 'b'], ['c'], ['d', 'e']]),
          expected=ragged_factory_ops.constant_value(
              [[b'A', b'B', b'C'], [b'c'], [b'F', b'G']])),
      dict(  # shape=[D1, (D2), (D3), (D4)]
          condition=ragged_factory_ops.constant_value([True, False]),
          x=ragged_factory_ops.constant_value([
              [[[], ['A']]],
              [[['B', 'C', 'D'], ['E', 'F']],
               [['G'], [], ['H'], ['I', 'J', 'K']]]
          ]),
          y=ragged_factory_ops.constant_value([[[['a']]], [[['b']]]]),
          expected=ragged_factory_ops.constant_value(
              [[[[], [b'A']]], [[[b'b']]]])),
  ])   # pyformat: disable
  def testRaggedWhere(self, condition, expected, x=None, y=None):
    result = ragged_where_op.where(condition, x, y)
    self.assertAllEqual(result, expected)

  @parameterized.parameters([
      dict(
          condition=[True, False],
          x=[1, 2],
          error=ValueError,
          message='x and y must be either both None or both non-None'),
      dict(
          condition=ragged_factory_ops.constant_value([[True, False, True],
                                                       [False, True]]),
          x=ragged_factory_ops.constant_value([['A', 'B', 'C'], ['D', 'E']]),
          y=[['a', 'b'], ['d', 'e']],
          error=ValueError,
          message='Input shapes do not match.'),
  ])
  def testRaggedWhereErrors(self, condition, error, message, x=None, y=None):
    with self.assertRaisesRegex(error, message):
      ragged_where_op.where(condition, x, y)


@test_util.run_all_in_graph_and_eager_modes
class RaggedWhereV2OpTest(test_util.TensorFlowTestCase, parameterized.TestCase):

  @parameterized.parameters([
      #=========================================================================
      # Coordinate-retrieval mode
      #=========================================================================
      dict(  # shape=[D1]
          condition=[True, False, True, False, True],
          expected=[[0], [2], [4]]),
      dict(  # shape=[D1, D2]
          condition=[[True, False], [False, True]],
          expected=[[0, 0], [1, 1]]),
      dict(  # shape=[D1, (D2)]
          condition=ragged_factory_ops.constant_value(
              [[True, False, True], [False, True]]),
          expected=[[0, 0], [0, 2], [1, 1]]),
      dict(  # shape=[D1, (D2), (D3)]
          condition=ragged_factory_ops.constant_value([
              [[True, False, True], [False, True]],
              [[True], [], [False], [False, True, False]]
          ]),
          expected=[[0, 0, 0], [0, 0, 2], [0, 1, 1],
                    [1, 0, 0], [1, 3, 1]]),
      dict(  # shape=[D1, (D2), D3]
          condition=ragged_factory_ops.constant_value([
              [[True, False], [False, True]],
              [[True, False], [False, False], [True, False], [False, True]]
          ], ragged_rank=1),
          expected=[[0, 0, 0], [0, 1, 1],
                    [1, 0, 0], [1, 2, 0], [1, 3, 1]]),
      dict(  # shape=[D1, (D2), (D3), (D4)]
          condition=ragged_factory_ops.constant_value([
              [[[], [True]]],
              [[[True, False, True], [False, True]],
               [[True], [], [False], [False, True, False]]]
          ]),
          expected=[[0, 0, 1, 0],
                    [1, 0, 0, 0], [1, 0, 0, 2], [1, 0, 1, 1],
                    [1, 1, 0, 0], [1, 1, 3, 1]]),

      #=========================================================================
      # Elementwise multiplexing
      #=========================================================================
      dict(  # shape=[]
          condition=True, x='A', y='a', expected=b'A'),
      dict(  # shape=[]
          condition=False, x='A', y='a', expected=b'a'),
      dict(  # shape=[D1]
          condition=[True, False, True],
          x=['A', 'B', 'C'],
          y=['a', 'b', 'c'],
          expected=[b'A', b'b', b'C']),
      dict(  # shape=[D1, D2]
          condition=[[True, False], [False, True]],
          x=[['A', 'B'], ['D', 'E']],
          y=[['a', 'b'], ['d', 'e']],
          expected=[[b'A', b'b'], [b'd', b'E']]),
      dict(  # shape=[D1, (D2)]
          condition=ragged_factory_ops.constant_value(
              [[True, False, True], [False, True]]),
          x=ragged_factory_ops.constant_value([['A', 'B', 'C'], ['D', 'E']]),
          y=ragged_factory_ops.constant_value([['a', 'b', 'c'], ['d', 'e']]),
          expected=ragged_factory_ops.constant_value(
              [[b'A', b'b', b'C'], [b'd', b'E']])),
      dict(  # shape=[D1, (D2), D3]
          condition=ragged_factory_ops.constant_value([
              [[True, False], [False, True]],
              [[True, False], [False, False], [True, False], [False, True]]
          ], ragged_rank=1),
          x=ragged_factory_ops.constant_value([
              [['A', 'B'], ['C', 'D']],
              [['E', 'F'], ['G', 'H'], ['I', 'J'], ['K', 'L']]
          ], ragged_rank=1),
          y=ragged_factory_ops.constant_value([
              [['a', 'b'], ['c', 'd']],
              [['e', 'f'], ['g', 'h'], ['i', 'j'], ['k', 'l']]
          ], ragged_rank=1),
          expected=ragged_factory_ops.constant_value([
              [[b'A', b'b'], [b'c', b'D']],
              [[b'E', b'f'], [b'g', b'h'], [b'I', b'j'], [b'k', b'L']]
          ], ragged_rank=1)),
      dict(  # shape=[D1, (D2), (D3), (D4)]
          condition=ragged_factory_ops.constant_value([
              [[[], [True]]],
              [[[True, False, True], [False, True]],
               [[True], [], [False], [False, True, False]]]
          ]),
          x=ragged_factory_ops.constant_value([
              [[[], ['A']]],
              [[['B', 'C', 'D'], ['E', 'F']],
               [['G'], [], ['H'], ['I', 'J', 'K']]]
          ]),
          y=ragged_factory_ops.constant_value([
              [[[], ['a']]],
              [[['b', 'c', 'd'], ['e', 'f']],
               [['g'], [], ['h'], ['i', 'j', 'k']]]
          ]),
          expected=ragged_factory_ops.constant_value([
              [[[], [b'A']]],
              [[[b'B', b'c', b'D'], [b'e', b'F']],
               [[b'G'], [], [b'h'], [b'i', b'J', b'k']]]
          ])),

      #=========================================================================
      # Broadcasting
      #=========================================================================
      dict(  # c.shape=[D1], x.shape=[D1, D2], y.shape=[D1, D2]
          condition=[[True], [False], [True]],
          x=[['A', 'B'], ['C', 'D'], ['E', 'F']],
          y=[['a', 'b'], ['c', 'd'], ['e', 'f']],
          expected=[[b'A', b'B'], [b'c', b'd'], [b'E', b'F']]),
      dict(  # c.shape=[D1], x.shape=[D1, (D2)], y.shape=[D1, (D2)]
          condition=[[True], [False], [True]],
          x=ragged_factory_ops.constant_value(
              [['A', 'B', 'C'], ['D', 'E'], ['F', 'G']]),
          y=ragged_factory_ops.constant_value(
              [['a', 'b', 'c'], ['d', 'e'], ['f', 'g']]),
          expected=ragged_factory_ops.constant_value(
              [[b'A', b'B', b'C'], [b'd', b'e'], [b'F', b'G']])),
      dict(  # c.shape=[D1, None], x.shape=[], y.shape=[]
          condition=ragged_factory_ops.constant_value(
              [[True, False, True, True], [True, False]]),
          x=10,
          y=20,
          expected=ragged_factory_ops.constant_value(
              [[10, 20, 10, 10], [10, 20]])),
      dict(  # c.shape=[D1, D2], x.shape=[D1, 1], y.shape=[1, D2]
          condition=[[True, False], [True, False], [False, True]],
          x=[[10], [20], [30]],
          y=[[40, 50]],
          expected=[[10, 50], [20, 50], [40, 30]]),
      dict(  # c.shape=[D1, (D2), D3], x.shape=[D1, (D2), 1], y.shape=[D3]
          condition=ragged_factory_ops.constant_value(
              [[[True, False], [False, True]], [[True, True]]],
              ragged_rank=1),
          x=ragged_factory_ops.constant_value([[[10], [20]], [[30]]],
                                              ragged_rank=1),
          y=np.array([[[40, 50]]]),
          expected=[[[10, 50], [40, 20]], [[30, 30]]]),
  ])   # pyformat: disable
  def testRaggedWhere(self, condition, expected, x=None, y=None):
    result = ragged_where_op.where_v2(condition, x, y)
    self.assertAllEqual(result, expected)

  def testUniformAndMixedRaggedRankWhereV2(self):
    # (3, 1) dense condition + uniform RaggedTensor x, y.
    cond_31 = np.array([[True], [False], [True]])
    x_31 = ragged_tensor.RaggedTensor.from_tensor(np.array([[1], [2], [3]]))
    y_31 = ragged_tensor.RaggedTensor.from_tensor(np.array([[10], [20], [30]]))
    res_31 = ragged_where_op.where_v2(cond_31, x_31, y_31)
    self.assertTrue(res_31.shape.is_compatible_with([3, 1]))
    self.assertAllEqual(res_31, [[1], [20], [3]])

    # (2, 2) dense/uniform RaggedTensor combinations.
    cond_22 = np.array([[True, False], [False, True]])
    x_22 = np.array([[1, 2], [3, 4]])
    y_22 = np.array([[5, 6], [7, 8]])
    cond_22_rt = ragged_tensor.RaggedTensor.from_tensor(cond_22)
    x_22_rt = ragged_tensor.RaggedTensor.from_tensor(x_22)
    y_22_rt = ragged_tensor.RaggedTensor.from_tensor(y_22)
    expected_22 = [[1, 6], [7, 4]]

    for c, x, y in [
        (cond_22, x_22_rt, y_22_rt),
        (cond_22_rt, x_22, y_22),
        (cond_22, x_22_rt, y_22),
        (cond_22_rt, x_22_rt, y_22_rt),
    ]:
      res = ragged_where_op.where_v2(c, x, y)
      self.assertTrue(res.shape.is_compatible_with([2, 2]))
      self.assertAllEqual(res, expected_22)

    # (1, 2) dense condition broadcast with (2, 2) uniform RaggedTensors.
    cond_12 = np.array([[True, False]])
    res_12 = ragged_where_op.where_v2(cond_12, x_22_rt, y_22_rt)
    self.assertTrue(res_12.shape.is_compatible_with([2, 2]))
    self.assertAllEqual(res_12, [[1, 6], [3, 8]])

    # Mismatched non-zero ragged_rank (1 vs 2) with identical (2, 2, 2) shape.
    cond_3d = ragged_tensor.RaggedTensor.from_tensor(
        np.array([
            [[True, False], [False, True]],
            [[True, True], [False, False]],
        ]),
        ragged_rank=1,
    )
    x_3d = ragged_tensor.RaggedTensor.from_tensor(
        np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]), ragged_rank=2
    )
    y_3d = ragged_tensor.RaggedTensor.from_tensor(
        np.array([[[10, 20], [30, 40]], [[50, 60], [70, 80]]]), ragged_rank=2
    )
    res_3d = ragged_where_op.where_v2(cond_3d, x_3d, y_3d)
    self.assertTrue(res_3d.shape.is_compatible_with([2, 2, 2]))
    self.assertEqual(res_3d.ragged_rank, 2)
    self.assertAllEqual(res_3d, [[[1, 20], [30, 4]], [[5, 6], [70, 80]]])

    # Preserve int32 row_splits_dtype with dense condition.
    x_i32 = ragged_tensor.RaggedTensor.from_tensor(
        x_22, row_splits_dtype=dtypes.int32
    )
    y_i32 = ragged_tensor.RaggedTensor.from_tensor(
        y_22, row_splits_dtype=dtypes.int32
    )
    res_i32 = ragged_where_op.where_v2(cond_22, x_i32, y_i32)
    self.assertEqual(res_i32.row_splits.dtype, dtypes.int32)
    self.assertAllEqual(res_i32, expected_22)

    # Empty uniform shapes (0, 2) and (2, 0).
    for shape in [(0, 2), (2, 0)]:
      cond_e = np.zeros(shape, dtype=bool)
      vals_e = np.zeros(shape, dtype=np.int32)
      x_e = ragged_tensor.RaggedTensor.from_tensor(vals_e)
      y_e = ragged_tensor.RaggedTensor.from_tensor(vals_e)
      res_e = ragged_where_op.where_v2(cond_e, x_e, y_e)
      self.assertTrue(res_e.shape.is_compatible_with(list(shape)))
      self.assertAllEqual(res_e, x_e)

    # Dense (2, 2) condition with non-uniform RaggedTensors of equal lengths.
    x_nonu = ragged_factory_ops.constant([[1, 2], [3, 4]])
    y_nonu = ragged_factory_ops.constant([[5, 6], [7, 8]])
    res_nonu = ragged_where_op.where_v2(cond_22, x_nonu, y_nonu)
    self.assertAllEqual(res_nonu, expected_22)

  @parameterized.parameters([
      dict(
          condition=[True, False],
          x=[1, 2],
          error=ValueError,
          message='x and y must be either both None or both non-None'),
      dict(
          condition=ragged_factory_ops.constant_value([[True, False, True],
                                                       [False, True]]),
          x=ragged_factory_ops.constant_value([['A', 'B', 'C'], ['D', 'E']]),
          y=[['a', 'b'], ['d', 'e']],
          error=errors.InvalidArgumentError,
          message=(
              r'must be broadcastable|Unable to broadcast|Cannot broadcast|'
              r'Condition x == y did not hold'
          ),
      ),
  ])
  def testRaggedWhereErrors(self, condition, error, message, x=None, y=None):
    with self.assertRaisesRegex(error, message):
      self.evaluate(ragged_where_op.where_v2(condition, x, y))


if __name__ == '__main__':
  googletest.main()
