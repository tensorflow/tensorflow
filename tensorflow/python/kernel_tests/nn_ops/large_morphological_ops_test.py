# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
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
"""Functional tests for morphological filtering operations."""

from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import gen_nn_ops
from tensorflow.python.ops import nn_ops
from tensorflow.python.platform import test


class LargeDilationTest(test.TestCase):
  """Tests that belong in morphological_ops_test.py, but use large inputs."""

  def testDilationInputRowsAboveInt32Max(self):
    # Regression test for a silent wrong result when an input dimension is
    # 2**31 or more. The CPU kernels read the dimensions back into int, so
    # input_rows became negative, every row looked out of bounds and the
    # output and filter gradient were never computed.
    #
    # A stride of 2**31 - 1 keeps the output at 2 rows, and a rate of 2 makes
    # the second filter row of the second output row read input row
    # 2**31 + 1, an index that also overflows int.
    #
    # CPU-only test, because the input alone needs 2.1 GB.
    input_rows = 2**31 + 2
    strides = [1, 2**31 - 1, 1, 1]
    rates = [1, 2, 1, 1]
    with ops.device("/cpu:0"):
      image = array_ops.ones([1, input_rows, 1, 1], dtype=dtypes.uint8)
      kernel = constant_op.constant([[[0]], [[1]]], dtype=dtypes.uint8)
      out = nn_ops.dilation2d(
          image, kernel, strides=strides, rates=rates, padding="VALID")
      kernel_grad = gen_nn_ops.dilation2d_backprop_filter(
          image,
          kernel,
          array_ops.ones([1, 2, 1, 1], dtype=dtypes.uint8),
          strides=strides,
          rates=rates,
          padding="VALID")
    with self.session(use_gpu=False):
      # Each output takes the max of 1 + 0 and 1 + 1, so the second filter
      # row wins for both outputs.
      self.assertAllEqual([[[[2]], [[2]]]], self.evaluate(out))
      self.assertAllEqual([[[0]], [[2]]], self.evaluate(kernel_grad))


if __name__ == "__main__":
  test.main()
