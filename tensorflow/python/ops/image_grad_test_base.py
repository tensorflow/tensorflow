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
"""Tests for Python ops defined in image_grad.py."""

from collections.abc import Sequence

from absl.testing import parameterized
import numpy as np

from tensorflow.python.eager import backprop
from tensorflow.python.eager import context
from tensorflow.python.eager import def_function
from tensorflow.python.framework import config
from tensorflow.python.framework import constant_op
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import errors_impl
from tensorflow.python.framework import tensor_spec
from tensorflow.python.framework import test_util
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import array_ops_stack
from tensorflow.python.ops import gen_image_ops
from tensorflow.python.ops import gradient_checker_v2
from tensorflow.python.ops import image_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.platform import test


@test_util.for_all_test_methods(test_util.disable_xla,
                                'align_corners=False not supported by XLA')
class ResizeNearestNeighborOpTestBase(test.TestCase):

  TYPES = [np.float16, np.float32, np.float64, dtypes.bfloat16.as_numpy_dtype]

  def testShapeIsCorrectAfterOp(self):
    in_shape = [1, 2, 2, 1]
    out_shape = [1, 4, 6, 1]

    for nptype in self.TYPES:
      x = np.arange(0, 4).reshape(in_shape).astype(nptype)

      input_tensor = constant_op.constant(x, shape=in_shape)
      resize_out = image_ops.resize_nearest_neighbor(input_tensor,
                                                     out_shape[1:3])
      with self.cached_session():
        self.assertEqual(out_shape, list(resize_out.get_shape()))
        resize_out = self.evaluate(resize_out)
      self.assertEqual(out_shape, list(resize_out.shape))

  def testGradFromResizeToLargerInBothDims(self):
    in_shape = [1, 2, 3, 1]
    out_shape = (1, 4, 6, 1)

    for nptype in self.TYPES:
      x = np.arange(0, 6).reshape(in_shape).astype(nptype)

      def resize_nn(t, shape=out_shape):
        return image_ops.resize_nearest_neighbor(t, shape[1:3])

      with self.cached_session():
        input_tensor = constant_op.constant(x, shape=in_shape)
        err = gradient_checker_v2.max_error(
            *gradient_checker_v2.compute_gradient(
                resize_nn, [input_tensor], delta=1 / 8))
        self.assertLess(err, 1e-3)

  def testGradFromResizeToSmallerInBothDims(self):
    in_shape = [1, 4, 6, 1]
    out_shape = (1, 2, 3, 1)

    for nptype in self.TYPES:
      x = np.arange(0, 24).reshape(in_shape).astype(nptype)

      def resize_nn(t, shape=out_shape):
        return image_ops.resize_nearest_neighbor(t, shape[1:3])

      with self.cached_session():
        input_tensor = constant_op.constant(x, shape=in_shape)
        err = gradient_checker_v2.max_error(
            *gradient_checker_v2.compute_gradient(
                resize_nn, [input_tensor], delta=1 / 8))
        self.assertLess(err, 1e-3)

  def testCompareGpuVsCpu(self):
    in_shape = [1, 4, 6, 3]
    out_shape = (1, 8, 16, 3)

    for nptype in self.TYPES:
      x = np.arange(0, np.prod(in_shape)).reshape(in_shape).astype(nptype)
      for align_corners in [True, False]:

        def resize_nn(t, shape=out_shape, align_corners=align_corners):
          return image_ops.resize_nearest_neighbor(
              t, shape[1:3], align_corners=align_corners)

        with self.cached_session(use_gpu=False):
          input_tensor = constant_op.constant(x, shape=in_shape)
          grad_cpu = gradient_checker_v2.compute_gradient(
              resize_nn, [input_tensor], delta=1 / 8)

        with self.cached_session():
          input_tensor = constant_op.constant(x, shape=in_shape)
          grad_gpu = gradient_checker_v2.compute_gradient(
              resize_nn, [input_tensor], delta=1 / 8)

        self.assertAllClose(grad_cpu, grad_gpu, rtol=1e-5, atol=1e-5)

  @test_util.run_in_graph_and_eager_modes
  def testGradGradNumerical(self):
    for nptype in self.TYPES:
      for grads_shape, image_size in (
          ([1, 5, 4, 2], [2, 3]),
          ([2, 2, 3, 2], [4, 5]),
          ([1, 3, 3, 1], [3, 3]),
          ([1, 1, 1, 1], [2, 3]),
          ([0, 2, 3, 1], [2, 3]),
          ([1, 0, 3, 1], [2, 3]),
          ([1, 2, 0, 1], [2, 3]),
          ([1, 2, 3, 0], [2, 3]),
      ):
        for align_corners, half_pixel_centers in (
            (False, False),
            (True, False),
            (False, True),
        ):
          with self.subTest(
              dtype=nptype,
              grads_shape=grads_shape,
              image_size=image_size,
              align_corners=align_corners,
              half_pixel_centers=half_pixel_centers,
          ):
            input_tensor = constant_op.constant(
                np.zeros(grads_shape, dtype=nptype)
            )

            def resize_grad(
                t,
                size=image_size,
                align_corners=align_corners,
                half_pixel_centers=half_pixel_centers,
            ):
              return gen_image_ops.resize_nearest_neighbor_grad(
                  t,
                  size,
                  align_corners=align_corners,
                  half_pixel_centers=half_pixel_centers,
              )

            with self.cached_session():
              analytical, numerical = gradient_checker_v2.compute_gradient(
                  resize_grad, [input_tensor], delta=1 / 8
              )
              self.assertAllEqual(analytical, numerical)

  @test_util.run_in_graph_and_eager_modes
  def testNestedGradientTape(self):
    for align_corners, half_pixel_centers in (
        (False, False),
        (True, False),
        (False, True),
    ):
      x = constant_op.constant(
          np.arange(6).reshape([1, 2, 3, 1]), dtype=dtypes.float32
      )
      with backprop.GradientTape() as outer_tape:
        outer_tape.watch(x)
        with backprop.GradientTape() as inner_tape:
          inner_tape.watch(x)
          resized = image_ops.resize_nearest_neighbor(
              x,
              [5, 4],
              align_corners=align_corners,
              half_pixel_centers=half_pixel_centers,
          )
          loss = math_ops.reduce_sum(resized * resized)
        gradient = inner_tape.gradient(loss, x)
      second_gradient = outer_tape.gradient(gradient, x)
      expected = gen_image_ops.resize_nearest_neighbor_grad(
          2 * array_ops.ones_like(resized),
          [2, 3],
          align_corners=align_corners,
          half_pixel_centers=half_pixel_centers,
      )
      self.assertAllEqual(
          self.evaluate(expected), self.evaluate(second_gradient)
      )

  @test_util.run_in_graph_and_eager_modes
  def testEmptyResizeGradients(self):
    for image_shape, size in (
        ([1, 2, 3, 1], [0, 3]),
        ([1, 2, 3, 1], [2, 0]),
        ([1, 0, 3, 1], [0, 2]),
        ([1, 2, 0, 1], [2, 0]),
        ([0, 2, 3, 1], [4, 5]),
        ([1, 2, 3, 0], [4, 5]),
    ):
      for align_corners, half_pixel_centers in (
          (False, False),
          (True, False),
          (False, True),
      ):
        with self.subTest(
            image_shape=image_shape,
            size=size,
            align_corners=align_corners,
            half_pixel_centers=half_pixel_centers,
        ):
          image = array_ops.zeros(image_shape)
          with backprop.GradientTape() as outer_tape:
            outer_tape.watch(image)
            with backprop.GradientTape() as inner_tape:
              inner_tape.watch(image)
              resized = image_ops.resize_nearest_neighbor(
                  image,
                  size,
                  align_corners=align_corners,
                  half_pixel_centers=half_pixel_centers,
              )
              loss = math_ops.reduce_sum(resized * resized)
            gradient = inner_tape.gradient(loss, image)
          second_gradient = outer_tape.gradient(gradient, image)
          self.assertAllEqual(self.evaluate(gradient), np.zeros(image_shape))
          self.assertAllEqual(
              self.evaluate(second_gradient), np.zeros(image_shape)
          )

  @test_util.run_in_graph_and_eager_modes
  def testEmptyInputCannotResizeToNonemptyOutput(self):
    for image_shape in ([1, 0, 3, 1], [1, 2, 0, 1]):
      with self.subTest(image_shape=image_shape):
        with self.assertRaisesRegex(
            errors_impl.InvalidArgumentError, 'input image must be of non-zero'
        ):
          self.evaluate(
              image_ops.resize_nearest_neighbor(
                  array_ops.zeros(image_shape), [2, 3]
              )
          )
    for size in ([0, 3], [2, 0]):
      with self.subTest(size=size):
        grads = array_ops.ones([1, 2, 3, 1])
        if not context.executing_eagerly():
          grads = array_ops.placeholder_with_default(grads, shape=[None] * 4)
        with self.assertRaisesRegex(
            errors_impl.InvalidArgumentError, 'positive for non-empty grads'
        ):
          self.evaluate(gen_image_ops.resize_nearest_neighbor_grad(grads, size))

  def testRejectsNegativeResizeSizeDuringTracing(self):
    for size in ([-1, 10], [10, -1]):
      with self.subTest(size=size):

        @def_function.function
        def resize():
          return image_ops.resize_nearest_neighbor(
              array_ops.zeros([1, 2, 3, 1]), size
          )

        with self.assertRaisesRegex(
            ValueError, 'size elements must be non-negative'
        ):
          resize.get_concrete_function()

  def testRejectsNegativeResizeGradSizeDuringTracing(self):
    for size in ([-1, 10], [10, -1]):
      with self.subTest(size=size):

        @def_function.function
        def resize_grad():
          return gen_image_ops.resize_nearest_neighbor_grad(
              array_ops.zeros([1, 2, 3, 1]), size
          )

        with self.assertRaisesRegex(
            ValueError, "shape_t's elements must be non-negative"
        ):
          resize_grad.get_concrete_function()

  def testRejectsEmptySizeForNonemptyGradsDuringTracing(self):
    for size in ([0, 3], [2, 0]):
      with self.subTest(size=size):

        @def_function.function
        def resize_grad():
          return gen_image_ops.resize_nearest_neighbor_grad(
              array_ops.ones([1, 2, 3, 1]), size
          )

        with self.assertRaisesRegex(
            ValueError,
            "shape_t's elements must be positive for non-empty grads",
        ):
          resize_grad.get_concrete_function()

  @test_util.run_deprecated_v1
  def testGradGradDynamicShape(self):
    with self.cached_session() as sess:
      grads = array_ops.placeholder(dtypes.float32, shape=[None] * 4)
      image_size = array_ops.placeholder(dtypes.int32, shape=[2])
      incoming_grad = array_ops.placeholder(dtypes.float32, shape=[None] * 4)
      for align_corners, half_pixel_centers in (
          (False, False),
          (True, False),
          (False, True),
      ):
        with test_util.AbstractGradientTape(use_tape=False) as tape:
          resized_grad = gen_image_ops.resize_nearest_neighbor_grad(
              grads,
              image_size,
              align_corners=align_corners,
              half_pixel_centers=half_pixel_centers,
          )
        gradient, size_gradient = tape.gradient(
            resized_grad, [grads, image_size], incoming_grad
        )
        self.assertIsNone(size_gradient)
        for grads_shape, size in (
            ([2, 5, 4, 2], [2, 3]),
            ([1, 1, 1, 1], [4, 5]),
            ([0, 2, 3, 1], [2, 3]),
            ([1, 0, 3, 1], [2, 3]),
            ([1, 2, 0, 1], [2, 3]),
            ([1, 2, 3, 0], [2, 3]),
        ):
          incoming = np.arange(
              grads_shape[0] * size[0] * size[1] * grads_shape[3],
              dtype=np.float32,
          ).reshape([grads_shape[0], *size, grads_shape[3]])
          expected = image_ops.resize_nearest_neighbor(
              incoming,
              grads_shape[1:3],
              align_corners=align_corners,
              half_pixel_centers=half_pixel_centers,
          )
          actual = sess.run(
              gradient,
              feed_dict={
                  grads: np.zeros(grads_shape, dtype=np.float32),
                  image_size: size,
                  incoming_grad: incoming,
              },
          )
          self.assertAllEqual(self.evaluate(expected), actual)

  @test_util.run_deprecated_v1
  def testGradGradStaticDimensionsAvoidControlFlow(self):
    with self.cached_session() as sess:
      for shape, feed_shape in (
          ([None, 5, 4, 2], [2, 5, 4, 2]),
          ([None, 5, 4, 2], [0, 5, 4, 2]),
          ([None, 0, None, 2], [1, 0, 3, 2]),
          ([None, None, None, 0], [1, 2, 3, 0]),
          ([0, None, None, None], [0, 2, 3, 1]),
      ):
        grads = array_ops.placeholder(dtypes.float32, shape=shape)
        with test_util.AbstractGradientTape(use_tape=False) as tape:
          resized_grad = gen_image_ops.resize_nearest_neighbor_grad(
              grads, [2, 3]
          )
        gradient = tape.gradient(resized_grad, grads)
        if shape[1] is not None and shape[2] is not None:
          self.assertEqual(gradient.op.inputs[1].op.type, 'Const')
        actual = sess.run(
            gradient,
            feed_dict={
                grads: np.zeros(feed_shape, dtype=np.float32),
            },
        )
        self.assertAllEqual(np.ones(feed_shape, dtype=np.float32), actual)
      for op in grads.graph.get_operations():
        self.assertNotIn(op.type, ('If', 'StatelessIf', 'Switch', 'Merge'))


class ResizeBilinearOpTestBase(test.TestCase, parameterized.TestCase):

  def _itGen(self, smaller_shape, larger_shape):
    up_sample = (smaller_shape, larger_shape)
    down_sample = (larger_shape, smaller_shape)
    pass_through = (larger_shape, larger_shape)
    shape_pairs = (up_sample, down_sample, pass_through)
    # Align corners is deprecated in TF2.0, but align_corners==False is not
    # supported by XLA.
    options = [(True, False)]
    if not test_util.is_xla_enabled():
      options += [(False, True), (False, False)]
    for align_corners, half_pixel_centers in options:
      for in_shape, out_shape in shape_pairs:
        yield in_shape, out_shape, align_corners, half_pixel_centers

  def _getJacobians(self,
                    in_shape,
                    out_shape,
                    align_corners=False,
                    half_pixel_centers=False,
                    dtype=np.float32,
                    use_gpu=False,
                    force_gpu=False):
    with self.cached_session(use_gpu=use_gpu, force_gpu=force_gpu):
      # Input values should not influence gradients
      x = np.arange(np.prod(in_shape)).reshape(in_shape).astype(dtype)
      input_tensor = constant_op.constant(x, shape=in_shape)

      def func(in_tensor):
        return image_ops.resize_bilinear(
            in_tensor,
            out_shape[1:3],
            align_corners=align_corners,
            half_pixel_centers=half_pixel_centers)

      return gradient_checker_v2.compute_gradient(func, [input_tensor])

  @parameterized.parameters(set((True, context.executing_eagerly())))
  def _testShapesParameterized(self, use_tape):

    TEST_CASES = [[1, 1], [2, 3], [5, 4]]  # pylint: disable=invalid-name

    for batch_size, channel_count in TEST_CASES:
      smaller_shape = [batch_size, 2, 3, channel_count]
      larger_shape = [batch_size, 4, 6, channel_count]
      for in_shape, out_shape, _, _ in self._itGen(smaller_shape, larger_shape):
        with test_util.AbstractGradientTape(use_tape=use_tape) as tape:
          # Input values should not influence shapes
          x = np.arange(np.prod(in_shape)).reshape(in_shape).astype(np.float32)
          input_tensor = constant_op.constant(x, shape=in_shape)
          tape.watch(input_tensor)
          resized_tensor = image_ops.resize_bilinear(input_tensor,
                                                     out_shape[1:3])
          self.assertEqual(out_shape, list(resized_tensor.get_shape()))

        grad_tensor = tape.gradient(resized_tensor, input_tensor)
        self.assertEqual(in_shape, list(grad_tensor.get_shape()))
        with self.cached_session():
          resized_values = self.evaluate(resized_tensor)
          self.assertEqual(out_shape, list(resized_values.shape))
          grad_values = self.evaluate(grad_tensor)
          self.assertEqual(in_shape, list(grad_values.shape))

  @parameterized.parameters({
      'batch_size': 1,
      'channel_count': 1
  }, {
      'batch_size': 4,
      'channel_count': 3
  }, {
      'batch_size': 3,
      'channel_count': 2
  })
  def testGradients(self, batch_size, channel_count):
    smaller_shape = [batch_size, 2, 3, channel_count]
    larger_shape = [batch_size, 5, 6, channel_count]
    for in_shape, out_shape, align_corners, half_pixel_centers in \
        self._itGen(smaller_shape, larger_shape):
      jacob_a, jacob_n = self._getJacobians(in_shape, out_shape, align_corners,
                                            half_pixel_centers)
      threshold = 5e-3
      self.assertAllClose(jacob_a, jacob_n, threshold, threshold)

  def testTypes(self):
    in_shape = [1, 4, 6, 1]
    out_shape = [1, 2, 3, 1]
    for use_gpu in [False, True]:
      for dtype in [
          np.float16, np.float32, np.float64, dtypes.bfloat16.as_numpy_dtype
      ]:
        jacob_a, jacob_n = self._getJacobians(
            in_shape, out_shape, dtype=dtype, use_gpu=use_gpu)
        if dtype in (np.float16, dtypes.bfloat16.as_numpy_dtype):
          # Compare fp16/bf16 analytical gradients to fp32 numerical gradients,
          # since fp16/bf16 numerical gradients are too imprecise unless great
          # care is taken with choosing the inputs and the delta. This is
          # a weaker, but pragmatic, check (in particular, it does not test
          # the op itself, only its gradient).
          _, jacob_n = self._getJacobians(
              in_shape, out_shape, dtype=np.float32, use_gpu=use_gpu)
        threshold = 1e-3
        if dtype == np.float64:
          threshold = 1e-5
        self.assertAllClose(jacob_a, jacob_n, threshold, threshold)

  @parameterized.parameters(set((True, context.executing_eagerly())))
  def testGradOnUnsupportedType(self, use_tape):
    in_shape = [1, 4, 6, 1]
    out_shape = [1, 2, 3, 1]

    with test_util.AbstractGradientTape(use_tape=use_tape) as tape:
      x = np.arange(0, 24).reshape(in_shape).astype(np.uint8)
      input_tensor = constant_op.constant(x, shape=in_shape)
      tape.watch(input_tensor)
      resize_out = image_ops.resize_bilinear(input_tensor, out_shape[1:3])
      with self.cached_session():
        grad = tape.gradient(resize_out, [input_tensor])
    self.assertEqual([None], grad)

  def _gpuVsCpuCase(self, in_shape, out_shape, align_corners,
                    half_pixel_centers, dtype):
    grad = {}
    for use_gpu in [False, True]:
      grad[use_gpu] = self._getJacobians(
          in_shape,
          out_shape,
          align_corners,
          half_pixel_centers,
          dtype=dtype,
          use_gpu=use_gpu)
    threshold = 1e-4
    # Note that this is comparing both analytical and numerical Jacobians
    self.assertAllClose(grad[False], grad[True], rtol=threshold, atol=threshold)

  @parameterized.parameters({
      'batch_size': 1,
      'channel_count': 1
  }, {
      'batch_size': 2,
      'channel_count': 3
  }, {
      'batch_size': 5,
      'channel_count': 4
  })
  def testCompareGpuVsCpu(self, batch_size, channel_count):
    smaller_shape = [batch_size, 4, 6, channel_count]
    larger_shape = [batch_size, 8, 16, channel_count]
    for params in self._itGen(smaller_shape, larger_shape):
      self._gpuVsCpuCase(*params, dtype=np.float32)

  def testCompareGpuVsCpuMultipleChannelIterations(self):
    self._gpuVsCpuCase(
        [2, 2, 2, 36],
        [2, 3, 3, 36],
        align_corners=False,
        half_pixel_centers=True,
        dtype=np.float32,
    )

  def testCompareGpuVsCpuFloat64(self):
    in_shape = [1, 5, 7, 1]
    out_shape = [1, 9, 11, 1]
    # Note that there is no 16-bit floating-point format registered for GPU
    self._gpuVsCpuCase(
        in_shape,
        out_shape,
        align_corners=True,
        half_pixel_centers=False,
        dtype=np.float64)


class ResizeBicubicOpTestBase(test.TestCase, parameterized.TestCase):
  """Tests resize bicubic ops."""

  def testShapeIsCorrectAfterOp(self):
    in_shape = [1, 2, 2, 1]
    out_shape = [1, 4, 6, 1]

    x = np.arange(0, 4).reshape(in_shape).astype(np.float32)

    for align_corners in [True, False]:
      input_tensor = constant_op.constant(x, shape=in_shape)
      resize_out = image_ops.resize_bicubic(
          input_tensor, out_shape[1:3], align_corners=align_corners)
      with self.cached_session():
        self.assertEqual(out_shape, list(resize_out.get_shape()))
        resize_out = self.evaluate(resize_out)
        self.assertEqual(out_shape, list(resize_out.shape))

  def testGradFromResizeToLargerInBothDims(self):
    in_shape = [1, 2, 3, 1]
    out_shape = [1, 4, 6, 1]

    x = np.arange(0, 6).reshape(in_shape).astype(np.float32)
    input_tensor = constant_op.constant(x, shape=in_shape)

    for align_corners in [True, False]:

      def func(input_tensor, align_corners=align_corners):
        return image_ops.resize_bicubic(
            input_tensor, out_shape[1:3], align_corners=align_corners)

      with self.cached_session():
        err = gradient_checker_v2.max_error(
            *gradient_checker_v2.compute_gradient(func, [input_tensor]))

      self.assertLess(err, 1e-3)

  def testGradFromResizeToSmallerInBothDims(self):
    in_shape = [1, 4, 6, 1]
    out_shape = [1, 2, 3, 1]

    x = np.arange(0, 24).reshape(in_shape).astype(np.float32)
    input_tensor = constant_op.constant(x, shape=in_shape)

    for align_corners in [True, False]:

      def func(input_tensor, align_corners=align_corners):
        return image_ops.resize_bicubic(
            input_tensor, out_shape[1:3], align_corners=align_corners)

      with self.cached_session():
        err = gradient_checker_v2.max_error(
            *gradient_checker_v2.compute_gradient(func, [input_tensor]))

      self.assertLess(err, 1e-3)

  @parameterized.parameters(set((True, context.executing_eagerly())))
  def testGradOnUnsupportedType(self, use_tape):
    with test_util.AbstractGradientTape(use_tape=use_tape) as tape:
      in_shape = [1, 4, 6, 1]
      out_shape = [1, 2, 3, 1]

      x = np.arange(0, 24).reshape(in_shape).astype(np.uint8)
      input_tensor = constant_op.constant(x, shape=in_shape)
      tape.watch(input_tensor)

      resize_out = image_ops.resize_bicubic(input_tensor, out_shape[1:3])
      with self.cached_session():
        grad = tape.gradient(resize_out, [input_tensor])
    self.assertEqual([None], grad)

  @test_util.run_in_graph_and_eager_modes
  def testGradForHalfAndBfloat16(self):
    # ResizeBicubicGrad has no half or bfloat16 kernel, so these images used to
    # get a None gradient.
    in_shape = [1, 4, 6, 1]
    out_shape = [1, 2, 3, 1]
    x = np.arange(0, 24).reshape(in_shape)
    weights = np.arange(0, 6).reshape(out_shape).astype(np.float32)

    def grad_for(dtype):
      input_tensor = constant_op.constant(x, dtype)
      with backprop.GradientTape() as tape:
        tape.watch(input_tensor)
        resize_out = image_ops.resize_bicubic(input_tensor, out_shape[1:3])
        loss = math_ops.reduce_sum(resize_out * weights)
      return tape.gradient(loss, input_tensor)

    expected = self.evaluate(grad_for(dtypes.float32))
    for dtype in [dtypes.float16, dtypes.bfloat16]:
      grad = grad_for(dtype)
      self.assertEqual(grad.dtype, dtype)
      self.assertAllClose(
          self.evaluate(math_ops.cast(grad, dtypes.float32)),
          expected,
          rtol=1e-2,
          atol=1e-2,
      )


class ScaleAndTranslateOpTestBase(test.TestCase):
  """Tests scale and translate op."""

  def testGrads(self):
    in_shape = [1, 2, 3, 1]
    out_shape = [1, 4, 6, 1]

    x = np.arange(0, 6).reshape(in_shape).astype(np.float32)

    kernel_types = [
        'lanczos1', 'lanczos3', 'lanczos5', 'gaussian', 'box', 'triangle',
        'keyscubic', 'mitchellcubic'
    ]
    scales = [(1.0, 1.0), (0.37, 0.47), (2.1, 2.1)]
    translations = [(0.0, 0.0), (3.14, 1.19), (2.1, 3.1), (100.0, 200.0)]
    for scale in scales:
      for translation in translations:
        for kernel_type in kernel_types:
          for antialias in [True, False]:
            with self.cached_session():
              input_tensor = constant_op.constant(x, shape=in_shape)

              def scale_trans(input_tensor,
                              scale=scale,
                              translation=translation,
                              kernel_type=kernel_type,
                              antialias=antialias):
                # pylint: disable=cell-var-from-loop
                return image_ops.scale_and_translate(
                    input_tensor,
                    out_shape[1:3],
                    scale=constant_op.constant(scale),
                    translation=constant_op.constant(translation),
                    kernel_type=kernel_type,
                    antialias=antialias)

              err = gradient_checker_v2.max_error(
                  *gradient_checker_v2.compute_gradient(scale_trans,
                                                        [input_tensor]))

            self.assertLess(err, 1e-3)

  @test_util.run_in_graph_and_eager_modes
  def testGradsForNonFloat32Images(self):
    # ScaleAndTranslateGrad only has a float32 kernel, so the gradient used to
    # fail for half, bfloat16 and double images.
    in_shape = [1, 2, 3, 1]
    out_shape = [1, 4, 6, 1]
    x = np.arange(0, 6).reshape(in_shape)
    weights = np.arange(0, 24).reshape(out_shape).astype(np.float32)

    def grad_for(dtype, kernel_type, antialias):
      input_tensor = constant_op.constant(x, dtype)
      with backprop.GradientTape() as tape:
        tape.watch(input_tensor)
        out = image_ops.scale_and_translate(
            input_tensor,
            out_shape[1:3],
            scale=constant_op.constant((0.37, 2.1)),
            translation=constant_op.constant((1.19, 0.0)),
            kernel_type=kernel_type,
            antialias=antialias,
        )
        loss = math_ops.reduce_sum(out * weights)
      return tape.gradient(loss, input_tensor)

    for kernel_type in ['lanczos3', 'gaussian', 'mitchellcubic']:
      for antialias in [True, False]:
        expected = self.evaluate(
            grad_for(dtypes.float32, kernel_type, antialias)
        )
        for dtype in [dtypes.float16, dtypes.bfloat16, dtypes.float64]:
          grad = grad_for(dtype, kernel_type, antialias)
          self.assertEqual(grad.dtype, dtype)
          self.assertAllClose(
              self.evaluate(math_ops.cast(grad, dtypes.float32)),
              expected,
              rtol=1e-2,
              atol=1e-2,
          )

  @test_util.run_in_graph_and_eager_modes
  def testGradOnUnsupportedType(self):
    in_shape = [1, 2, 3, 1]
    out_shape = [1, 4, 6, 1]
    x = np.arange(0, 6).reshape(in_shape).astype(np.uint8)
    input_tensor = constant_op.constant(x, shape=in_shape)
    scale = constant_op.constant((0.37, 2.1))
    translation = constant_op.constant((1.19, 0.0))
    with backprop.GradientTape() as tape:
      tape.watch(input_tensor)
      tape.watch(scale)
      out = image_ops.scale_and_translate(
          input_tensor, out_shape[1:3], scale=scale, translation=translation
      )
    grad_image, grad_scale = tape.gradient(out, [input_tensor, scale])
    self.assertIsNone(grad_image)
    self.assertIsNone(grad_scale)

  def testIdentityGrads(self):
    """Tests that Gradients for 1.0 scale should be ones for some kernels."""
    in_shape = [1, 2, 3, 1]
    out_shape = [1, 4, 6, 1]

    x = np.arange(0, 6).reshape(in_shape).astype(np.float32)

    kernel_types = ['lanczos1', 'lanczos3', 'lanczos5', 'triangle', 'keyscubic']
    scale = (1.0, 1.0)
    translation = (0.0, 0.0)
    antialias = True
    for kernel_type in kernel_types:
      with self.cached_session():
        input_tensor = constant_op.constant(x, shape=in_shape)
        with backprop.GradientTape() as tape:
          tape.watch(input_tensor)
          scale_and_translate_out = image_ops.scale_and_translate(
              input_tensor,
              out_shape[1:3],
              scale=constant_op.constant(scale),
              translation=constant_op.constant(translation),
              kernel_type=kernel_type,
              antialias=antialias)
        grad = tape.gradient(scale_and_translate_out, input_tensor)[0]
        grad_v = self.evaluate(grad)
        self.assertAllClose(np.ones_like(grad_v), grad_v)


class CropAndResizeOpTestBase(test.TestCase):

  def testShapeIsCorrectAfterOp(self):
    batch = 2
    image_height = 3
    image_width = 4
    crop_height = 4
    crop_width = 5
    depth = 2
    num_boxes = 2

    image_shape = [batch, image_height, image_width, depth]
    crop_size = [crop_height, crop_width]
    crops_shape = [num_boxes, crop_height, crop_width, depth]

    image = np.arange(0, batch * image_height * image_width *
                      depth).reshape(image_shape).astype(np.float32)
    boxes = np.array([[0, 0, 1, 1], [.1, .2, .7, .8]], dtype=np.float32)
    box_ind = np.array([0, 1], dtype=np.int32)

    crops = image_ops.crop_and_resize(
        constant_op.constant(image, shape=image_shape),
        constant_op.constant(boxes, shape=[num_boxes, 4]),
        constant_op.constant(box_ind, shape=[num_boxes]),
        constant_op.constant(crop_size, shape=[2]))
    with self.session():
      self.assertEqual(crops_shape, list(crops.get_shape()))
      crops = self.evaluate(crops)
      self.assertEqual(crops_shape, list(crops.shape))

  def testMalformedEmptyBoxesRaisesError(self):
    # Regression test for GitHub issue 123397: rank-1 empty `boxes` or
    # rank-2 empty `box_ind` used to pass validation and crash the process
    # with a fatal CHECK failure instead of raising InvalidArgumentError.
    grads = array_ops.zeros([0, 1, 1, 1], dtype=dtypes.float32)
    image = array_ops.zeros([2, 7, 7, 1], dtype=dtypes.float32)
    image_size = constant_op.constant([2, 7, 7, 1], dtype=dtypes.int32)
    valid_boxes = array_ops.zeros([0, 4], dtype=dtypes.float32)
    valid_box_ind = array_ops.zeros([0], dtype=dtypes.int32)
    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError), 'boxes must be 2-D'
    ):
      self.evaluate(
          gen_image_ops.crop_and_resize_grad_image(
              grads=grads,
              boxes=array_ops.zeros([0], dtype=dtypes.float32),
              box_ind=valid_box_ind,
              image_size=image_size,
              T=dtypes.float32,
          )
      )
    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError), 'box_index must be 1-D'
    ):
      self.evaluate(
          gen_image_ops.crop_and_resize_grad_image(
              grads=grads,
              boxes=valid_boxes,
              box_ind=array_ops.zeros([0, 0], dtype=dtypes.int32),
              image_size=image_size,
              T=dtypes.float32,
          )
      )
    # Empty boxes with the wrong number of columns must be rejected too.
    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError), '4 columns|must be 4'
    ):
      self.evaluate(
          gen_image_ops.crop_and_resize_grad_image(
              grads=grads,
              boxes=array_ops.zeros([0, 5], dtype=dtypes.float32),
              box_ind=valid_box_ind,
              image_size=image_size,
              T=dtypes.float32,
          )
      )
    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError), 'boxes must be 2-D'
    ):
      self.evaluate(
          gen_image_ops.crop_and_resize_grad_boxes(
              grads=grads,
              image=image,
              boxes=array_ops.zeros([0], dtype=dtypes.float32),
              box_ind=valid_box_ind,
          )
      )
    # Rank-2 empty box_ind for the boxes gradient.
    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError), 'box_index must be 1-D'
    ):
      self.evaluate(
          gen_image_ops.crop_and_resize_grad_boxes(
              grads=grads,
              image=image,
              boxes=valid_boxes,
              box_ind=array_ops.zeros([0, 0], dtype=dtypes.int32),
          )
      )
    # Well-formed empty inputs must keep working.
    output = self.evaluate(
        gen_image_ops.crop_and_resize_grad_image(
            grads=grads,
            boxes=valid_boxes,
            box_ind=valid_box_ind,
            image_size=image_size,
            T=dtypes.float32,
        )
    )
    self.assertEqual((2, 7, 7, 1), output.shape)
    output = self.evaluate(
        gen_image_ops.crop_and_resize_grad_boxes(
            grads=grads, image=image, boxes=valid_boxes, box_ind=valid_box_ind
        )
    )
    self.assertEqual((0, 4), output.shape)

  def _randomUniformAvoidAnchors(self, low, high, anchors, radius, num_samples):
    """Generate samples that are far enough from a set of anchor points.

    We generate uniform samples in [low, high], then reject those that are less
    than radius away from any point in anchors. We stop after we have accepted
    num_samples samples.

    Args:
      low: The lower end of the interval.
      high: The upper end of the interval.
      anchors: A list of length num_crops with anchor points to avoid.
      radius: Distance threshold for the samples from the anchors.
      num_samples: How many samples to produce.

    Returns:
      samples: A list of length num_samples with the accepted samples.
    """
    self.assertTrue(low < high)
    self.assertTrue(radius >= 0)
    num_anchors = len(anchors)
    # Make sure that at least half of the interval is not forbidden.
    self.assertTrue(2 * radius * num_anchors < 0.5 * (high - low))
    anchors = np.reshape(anchors, num_anchors)
    samples = []
    while len(samples) < num_samples:
      sample = np.random.uniform(low, high)
      if np.all(np.fabs(sample - anchors) > radius):
        samples.append(sample)
    return samples

  def testGradRandomBoxes(self):
    """Test that the gradient is correct for randomly generated boxes.

    The mapping is piecewise differentiable with respect to the box coordinates.
    The points where the function is not differentiable are those which are
    mapped to image pixels, i.e., the normalized y coordinates in
    np.linspace(0, 1, image_height) and normalized x coordinates in
    np.linspace(0, 1, image_width). Make sure that the box coordinates are
    sufficiently far away from those rectangular grid centers that are points of
    discontinuity, so that the finite difference Jacobian is close to the
    computed one.
    """
    np.random.seed(1)  # Make it reproducible.
    delta = 1e-3
    radius = 2 * delta
    low, high = -0.5, 1.5  # Also covers the case of extrapolation.

    image_height = 4
    for image_width in range(1, 3):
      for crop_height in range(1, 3):
        for crop_width in range(2, 4):
          for depth in range(1, 3):
            for num_boxes in range(1, 3):

              batch = num_boxes
              image_shape = [batch, image_height, image_width, depth]
              crop_size = [crop_height, crop_width]

              image = np.arange(0, batch * image_height * image_width *
                                depth).reshape(image_shape).astype(np.float32)
              boxes = []
              for _ in range(num_boxes):
                # pylint: disable=unbalanced-tuple-unpacking
                y1, y2 = self._randomUniformAvoidAnchors(
                    low, high, np.linspace(0, 1, image_height), radius, 2)
                x1, x2 = self._randomUniformAvoidAnchors(
                    low, high, np.linspace(0, 1, image_width), radius, 2)
                # pylint: enable=unbalanced-tuple-unpacking
                boxes.append([y1, x1, y2, x2])

              boxes = np.array(boxes, dtype=np.float32)
              box_ind = np.arange(batch, dtype=np.int32)

              image_tensor = constant_op.constant(image, shape=image_shape)
              boxes_tensor = constant_op.constant(boxes, shape=[num_boxes, 4])
              box_ind_tensor = constant_op.constant(box_ind, shape=[num_boxes])

              def crop_resize(image_tensor, boxes_tensor):
                # pylint: disable=cell-var-from-loop
                return image_ops.crop_and_resize(
                    image_tensor, boxes_tensor, box_ind_tensor,
                    constant_op.constant(crop_size, shape=[2]))

              with test_util.device(use_gpu=True):
                with self.cached_session():
                  # pylint: disable=cell-var-from-loop
                  if (config.is_op_determinism_enabled() and
                      test_util.is_gpu_available()):
                    with self.assertRaises(errors_impl.UnimplementedError):
                      gradient_checker_v2.compute_gradient(
                          lambda x: crop_resize(x, boxes_tensor),
                          [image_tensor])
                    with self.assertRaises(errors_impl.UnimplementedError):
                      gradient_checker_v2.compute_gradient(
                          lambda x: crop_resize(image_tensor, x),
                          [boxes_tensor])
                  else:
                    err1 = gradient_checker_v2.max_error(
                        *gradient_checker_v2.compute_gradient(
                            lambda x: crop_resize(x, boxes_tensor),
                            [image_tensor]))
                    err2 = gradient_checker_v2.max_error(
                        *gradient_checker_v2.compute_gradient(
                            lambda x: crop_resize(image_tensor, x),
                            [boxes_tensor]))
                    err = max(err1, err2)
                    self.assertLess(err, 2e-3)

  def testGradOpsWithNonFiniteBoxes(self):
    # The forward CPU kernel rejects non-finite boxes, so call the gradient
    # ops directly to reach the backward kernels (#124955).
    grads = np.ones((1, 2, 2, 1), dtype=np.float32)
    box_ind = np.array([0], dtype=np.int32)
    image_size = np.array([1, 4, 4, 1], dtype=np.int32)
    for dtype in [dtypes.float16, dtypes.float32, dtypes.float64]:
      image = np.ones((1, 4, 4, 1), dtype=dtype.as_numpy_dtype)
      for bad_val in [np.nan, np.inf, -np.inf]:
        for col in range(4):
          boxes_np = np.array([[0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
          boxes_np[0, col] = bad_val
          grad_image = self.evaluate(
              gen_image_ops.crop_and_resize_grad_image(
                  grads, boxes_np, box_ind, image_size, T=dtype
              )
          )
          grad_boxes = self.evaluate(
              gen_image_ops.crop_and_resize_grad_boxes(
                  grads, image, boxes_np, box_ind
              )
          )
          self.assertAllEqual(np.zeros((1, 4, 4, 1)), grad_image)
          self.assertAllEqual(np.zeros((1, 4)), grad_boxes)

  def testEmptyTensorRankCheck(self):
    grads = np.ones((0, 2, 2, 1), dtype=np.float32)
    image = np.ones((1, 4, 4, 1), dtype=np.float32)
    image_size = np.array([1, 4, 4, 1], dtype=np.int32)

    raw_grad_boxes = gen_image_ops.crop_and_resize_grad_boxes
    raw_grad_image = gen_image_ops.crop_and_resize_grad_image

    # 1. 0 elements, invalid boxes columns.
    boxes_bad_cols = np.zeros((0, 5), dtype=np.float32)
    box_ind_valid = np.zeros((0,), dtype=np.int32)

    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError),
        'boxes must have 4 columns',
    ):
      self.evaluate(
          raw_grad_boxes(
              grads=grads,
              image=image,
              boxes=boxes_bad_cols,
              box_ind=box_ind_valid,
          )
      )
    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError),
        'boxes must have 4 columns',
    ):
      self.evaluate(
          raw_grad_image(
              grads=grads,
              boxes=boxes_bad_cols,
              box_ind=box_ind_valid,
              image_size=image_size,
              T=dtypes.float32,
          )
      )

    # 2. 0 elements, invalid box_index rank.
    boxes_valid = np.zeros((0, 4), dtype=np.float32)
    box_ind_bad_rank = np.zeros((0, 6), dtype=np.int32)

    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError),
        'box_index must be 1-D',
    ):
      self.evaluate(
          raw_grad_boxes(
              grads=grads,
              image=image,
              boxes=boxes_valid,
              box_ind=box_ind_bad_rank,
          )
      )
    with self.assertRaisesRegex(
        (errors_impl.InvalidArgumentError, ValueError),
        'box_index must be 1-D',
    ):
      self.evaluate(
          raw_grad_image(
              grads=grads,
              boxes=boxes_valid,
              box_ind=box_ind_bad_rank,
              image_size=image_size,
              T=dtypes.float32,
          )
      )

  @test_util.run_in_graph_and_eager_modes
  @test_util.disable_xla('Tests raw GPU kernel >INT32_MAX indexing')
  def testLargeImageInt32IndexOverflowOnGpu(self):
    if not test_util.is_gpu_available() or config.is_op_determinism_enabled():
      self.skipTest('Requires non-deterministic GPU execution')
    # 46342 * 46342 = 2,147,580,964 > INT32_MAX; pixel (46341, 46341) has
    # flat offset 46341 * 46342 + 46341 = 2,147,580,963 > INT32_MAX.
    height = 46342
    width = 46342
    image_shape = [1, 46342, 46342, 1]
    try:
      with test_util.device(use_gpu=True):
        grads = constant_op.constant([[[[3.0]]]], dtype=dtypes.float32)
        boxes = constant_op.constant(
            [[1.0, 1.0, 1.0, 1.0]], dtype=dtypes.float32
        )
        box_ind = constant_op.constant([0], dtype=dtypes.int32)
        image_size = constant_op.constant(image_shape, dtype=dtypes.int32)

        image = None
        for method in ('bilinear', 'nearest'):
          del image
          image = gen_image_ops.crop_and_resize_grad_image(
              grads=grads,
              boxes=boxes,
              box_ind=box_ind,
              image_size=image_size,
              T=dtypes.float16,
              method=method,
          )
          corner_val, origin_val = self.evaluate([
              image[0, height - 1, width - 1, 0],
              image[0, 0, 0, 0],
          ])
          self.assertAllClose(corner_val, 3.0)
          self.assertAllClose(origin_val, 0.0)

        for method in ('bilinear', 'nearest'):
          crop = image_ops.crop_and_resize(
              image, boxes, box_ind, [1, 1], method=method
          )
          self.assertAllClose(self.evaluate(crop), [[[[3.0]]]])

        offset = (height - 1.5) / (height - 1)
        inner_boxes = constant_op.constant(
            [[offset, offset, offset, offset]], dtype=dtypes.float32
        )
        grad_boxes = gen_image_ops.crop_and_resize_grad_boxes(
            grads=grads, image=image, boxes=inner_boxes, box_ind=box_ind
        )
        expected_grad = 3.0 * 1.5 * 0.5 * (height - 1)
        self.assertAllClose(self.evaluate(grad_boxes), [[expected_grad] * 4])
    except errors_impl.ResourceExhaustedError:
      self.skipTest('Insufficient GPU memory for large image test')


@test_util.run_all_in_graph_and_eager_modes
class RGBToHSVOpTestBase(test.TestCase):

  TYPES = [np.float32, np.float64]

  def testShapeIsCorrectAfterOp(self):
    in_shape = [2, 20, 30, 3]
    out_shape = [2, 20, 30, 3]

    for nptype in self.TYPES:
      x = np.random.randint(0, high=255, size=[2, 20, 30, 3]).astype(nptype)
      rgb_input_tensor = constant_op.constant(x, shape=in_shape)
      hsv_out = gen_image_ops.rgb_to_hsv(rgb_input_tensor)
      with self.cached_session():
        self.assertEqual(out_shape, list(hsv_out.get_shape()))
      hsv_out = self.evaluate(hsv_out)
      self.assertEqual(out_shape, list(hsv_out.shape))

  def testRGBToHSVGradSimpleCase(self):

    def f(x):
      return gen_image_ops.rgb_to_hsv(x)

    for nptype in self.TYPES:
      # Building a simple input tensor to avoid any discontinuity
      x = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8,
                                                       0.9]]).astype(nptype)
      rgb_input_tensor = constant_op.constant(x, shape=x.shape)
      # Computing Analytical and Numerical gradients of f(x)
      analytical, numerical = gradient_checker_v2.compute_gradient(
          f, [rgb_input_tensor])
      self.assertAllClose(numerical, analytical, atol=1e-4)

  def testRGBToHSVGradRandomCase(self):

    def f(x):
      return gen_image_ops.rgb_to_hsv(x)

    np.random.seed(0)
    # Building a simple input tensor to avoid any discontinuity
    x = np.random.rand(1, 5, 5, 3).astype(np.float32)
    rgb_input_tensor = constant_op.constant(x, shape=x.shape)
    # Computing Analytical and Numerical gradients of f(x)
    self.assertLess(
        gradient_checker_v2.max_error(
            *gradient_checker_v2.compute_gradient(f, [rgb_input_tensor])), 1e-4)

  def testRGBToHSVGradSpecialCaseRGreatest(self):
    # This test tests a specific subset of the input space
    # with a dummy function implemented with native TF operations.
    in_shape = [2, 10, 20, 3]

    def f(x):
      return gen_image_ops.rgb_to_hsv(x)

    def f_dummy(x):
      # This dummy function is a implementation of RGB to HSV using
      # primitive TF functions for one particular case when R>G>B.
      r = x[..., 0]
      g = x[..., 1]
      b = x[..., 2]
      # Since MAX = r and MIN = b, we get the following h,s,v values.
      v = r
      s = 1 - math_ops.div_no_nan(b, r)
      h = 60 * math_ops.div_no_nan(g - b, r - b)
      h = h / 360
      return array_ops_stack.stack([h, s, v], axis=-1)

    # Building a custom input tensor where R>G>B
    x_reds = np.ones((in_shape[0], in_shape[1], in_shape[2])).astype(np.float32)
    x_greens = 0.5 * np.ones(
        (in_shape[0], in_shape[1], in_shape[2])).astype(np.float32)
    x_blues = 0.2 * np.ones(
        (in_shape[0], in_shape[1], in_shape[2])).astype(np.float32)
    x = np.stack([x_reds, x_greens, x_blues], axis=-1)
    rgb_input_tensor = constant_op.constant(x, shape=in_shape)

    # Computing Analytical and Numerical gradients of f(x)
    analytical, numerical = gradient_checker_v2.compute_gradient(
        f, [rgb_input_tensor])
    # Computing Analytical and Numerical gradients of f_dummy(x)
    analytical_dummy, numerical_dummy = gradient_checker_v2.compute_gradient(
        f_dummy, [rgb_input_tensor])
    self.assertAllClose(numerical, analytical, atol=1e-4)
    self.assertAllClose(analytical_dummy, analytical, atol=1e-4)
    self.assertAllClose(numerical_dummy, numerical, atol=1e-4)


@test_util.run_all_in_graph_and_eager_modes
class HSVToRGBOpTestBase(test.TestCase, parameterized.TestCase):
  """Tests the gradient of tf.image.hsv_to_rgb."""

  @parameterized.named_parameters(
      ('float32', np.float32, 2e-4),
      ('float64', np.float64, 1e-8),
  )
  def testGradMatchesFiniteDifferencesAcrossSectors(
      self, nptype: type[np.floating], tol: float
  ) -> None:
    hues = [(sector + 0.5) / 6.0 for sector in range(6)]
    sv_pairs = [(0.0, 0.5), (1.0, 0.7), (0.6, 0.0), (0.6, 0.8), (0.35, 0.9)]
    pixels = np.array(
        [[[h, s, v] for s, v in sv_pairs] for h in hues], dtype=nptype
    )
    hsv_tensor = constant_op.constant(pixels)
    analytical, numerical = gradient_checker_v2.compute_gradient(
        image_ops.hsv_to_rgb, [hsv_tensor]
    )
    self.assertLess(gradient_checker_v2.max_error(analytical, numerical), tol)

  @parameterized.named_parameters(
      ('rank1_float32', (3,), np.float32, 2e-4),
      ('rank3_float32', (2, 3, 3), np.float32, 2e-4),
      ('rank4_float64', (2, 2, 3, 3), np.float64, 1e-8),
  )
  def testGradMatchesFiniteDifferencesForRandomInteriorInputs(
      self, shape: tuple[int, ...], nptype: type[np.floating], tol: float
  ) -> None:
    rng = np.random.default_rng(42)
    leading = shape[:-1]
    sectors = rng.integers(0, 6, size=leading)
    # Keep hues well inside each sector so finite differences stay off kinks.
    h = (sectors + rng.uniform(0.15, 0.85, size=leading)) / 6.0
    s = rng.uniform(0.05, 0.95, size=leading)
    v = rng.uniform(0.05, 0.95, size=leading)
    hsv_np = np.stack([h, s, v], axis=-1).astype(nptype)
    hsv_tensor = constant_op.constant(hsv_np)
    analytical, numerical = gradient_checker_v2.compute_gradient(
        image_ops.hsv_to_rgb, [hsv_tensor]
    )
    self.assertLess(gradient_checker_v2.max_error(analytical, numerical), tol)

  def testGradOutOfRangeHues(self) -> None:
    hsv_np = np.array(
        [
            [-0.75, 0.4, 0.8],
            [-0.25, 0.9, 0.5],
            [1.25, 0.6, 0.7],
            [1.75, 0.3, 0.9],
        ],
        dtype=np.float64,
    )
    hsv_tensor = constant_op.constant(hsv_np)
    analytical, numerical = gradient_checker_v2.compute_gradient(
        image_ops.hsv_to_rgb, [hsv_tensor]
    )
    self.assertLess(gradient_checker_v2.max_error(analytical, numerical), 1e-8)

    weights = constant_op.constant(
        [
            [1.0, -2.0, 3.0],
            [0.5, 1.5, -1.0],
            [2.0, 0.25, 0.75],
            [-1.0, 2.0, 4.0],
        ],
        dtype=dtypes.float64,
    )
    with backprop.GradientTape() as tape:
      tape.watch(hsv_tensor)
      loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv_tensor) * weights)
    grad = tape.gradient(loss, hsv_tensor)
    self.assertIsNotNone(grad)
    grad_val = self.evaluate(grad)
    self.assertAllEqual(grad_val[..., 0], np.zeros((4,), dtype=np.float64))

  def testGradAtSectorBreakpoints(self) -> None:
    hues = np.array([k / 6.0 for k in range(7)], dtype=np.float64)
    s = np.full_like(hues, 0.6)
    v = np.full_like(hues, 0.8)
    hsv_np = np.stack([hues, s, v], axis=-1)
    weights_np = np.array(
        [
            [1.0, 2.0, 3.0],
            [-1.0, 0.5, 2.0],
            [0.25, -1.5, 0.75],
            [2.0, 1.0, -0.5],
            [-0.5, 3.0, 1.0],
            [1.5, -2.0, 0.5],
            [0.75, 0.25, -1.25],
        ],
        dtype=np.float64,
    )
    hsv_tensor = constant_op.constant(hsv_np)
    weights = constant_op.constant(weights_np)
    with backprop.GradientTape() as tape:
      tape.watch(hsv_tensor)
      loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv_tensor) * weights)
    grad = tape.gradient(loss, hsv_tensor)
    self.assertIsNotNone(grad)
    grad_val = self.evaluate(grad)
    self.assertTrue(np.all(np.isfinite(grad_val)))
    self.assertAllEqual(grad_val[..., 0], np.zeros_like(hues))

    # Verify exact closed-form dL/ds and dL/dv at every sector boundary.
    dh = hues * 6.0
    chroma = np.stack(
        [
            np.clip(np.abs(dh - 3.0) - 1.0, 0.0, 1.0),
            np.clip(2.0 - np.abs(dh - 2.0), 0.0, 1.0),
            np.clip(2.0 - np.abs(dh - 4.0), 0.0, 1.0),
        ],
        axis=-1,
    )
    expected_ds = v * np.sum(weights_np * (chroma - 1.0), axis=-1)
    expected_dv = np.sum(
        weights_np * ((1.0 - s[:, None]) + s[:, None] * chroma), axis=-1
    )
    self.assertAllClose(grad_val[..., 1], expected_ds, atol=1e-12)
    self.assertAllClose(grad_val[..., 2], expected_dv, atol=1e-12)

  @parameterized.named_parameters(
      ('float16', dtypes.float16, 2e-2),
      ('bfloat16', dtypes.bfloat16, 8e-2),
  )
  def testGradLowPrecisionTypesOnCpu(
      self, dtype: dtypes.DType, tol: float
  ) -> None:
    hsv_np = np.array(
        [
            [0.08, 0.7, 0.9],
            [0.25, 0.6, 0.8],
            [0.42, 0.5, 0.6],
            [0.58, 0.8, 0.7],
            [0.75, 0.4, 0.5],
            [0.92, 0.9, 0.4],
        ],
        dtype=np.float64,
    )
    weights_np = np.array(
        [
            [1.0, -0.5, 0.25],
            [0.5, 1.0, -0.75],
            [-1.0, 0.25, 0.5],
            [0.75, -1.0, 0.5],
            [0.25, 0.5, -1.0],
            [-0.5, 0.75, 1.0],
        ],
        dtype=np.float64,
    )
    with test_util.force_cpu():
      ref_hsv = constant_op.constant(hsv_np, dtype=dtypes.float64)
      ref_weights = constant_op.constant(weights_np, dtype=dtypes.float64)
      with backprop.GradientTape() as tape:
        tape.watch(ref_hsv)
        ref_loss = math_ops.reduce_sum(
            image_ops.hsv_to_rgb(ref_hsv) * ref_weights
        )
      expected = self.evaluate(tape.gradient(ref_loss, ref_hsv))

      low_hsv = constant_op.constant(hsv_np, dtype=dtype)
      low_weights = constant_op.constant(weights_np, dtype=dtype)
      with backprop.GradientTape() as tape:
        tape.watch(low_hsv)
        low_loss = math_ops.reduce_sum(
            image_ops.hsv_to_rgb(low_hsv) * low_weights
        )
      grad = tape.gradient(low_loss, low_hsv)
      self.assertIsNotNone(grad)
      self.assertEqual(grad.dtype, dtype)
      actual = self.evaluate(math_ops.cast(grad, dtypes.float64))
      self.assertAllClose(actual, expected, rtol=tol, atol=tol)

  def testGradSaturationFloat16Scaling(self) -> None:
    with test_util.force_cpu():
      hsv = constant_op.constant(
          [
              [0.0, 1.0, 0.5],
              [0.0, 1.0, 0.0],
              [0.25, 2.0**-14, 2.0**-14],
              [0.25, 1.0, 2.0**-24],
          ],
          dtype=dtypes.float16,
      )
      weights = constant_op.constant(
          [
              [0.0, 40000.0, 40000.0],
              [0.0, 40000.0, 40000.0],
              [32768.0, 0.0, 0.0],
              [32768.0, 0.0, 0.0],
          ],
          dtype=dtypes.float16,
      )
      with backprop.GradientTape() as tape:
        tape.watch(hsv)
        loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv) * weights)
      grad = tape.gradient(loss, hsv)
      self.assertIsNotNone(grad)
      grad_val = self.evaluate(grad)
    expected = np.array(
        [
            [0.0, -40000.0, 0.0],
            [0.0, 0.0, 0.0],
            [-0.000732421875, -1.0, 32768.0],
            [-0.01171875, -0.0009765625, 16384.0],
        ],
        dtype=np.float16,
    )
    self.assertAllEqual(grad_val, expected)

  @parameterized.named_parameters(
      ('bfloat16', dtypes.bfloat16, -80, -80, 120),
      ('float32', dtypes.float32, -80, -80, 120),
      ('float64', dtypes.float64, -550, -550, 1000),
      ('small_bfloat16', dtypes.bfloat16, -64, 0, -64),
      ('small_float32', dtypes.float32, -64, 0, -64),
      ('small_float64', dtypes.float64, -512, 0, -512),
  )
  def testGradHueScalingNonFloat16(
      self, dtype: dtypes.DType, s_exp: int, v_exp: int, w_exp: int
  ) -> None:
    s = 2.0**s_exp
    v = 2.0**v_exp
    w = 2.0**w_exp
    with test_util.force_cpu():
      hsv = constant_op.constant([0.25, s, v], dtype=dtype)
      weights = constant_op.constant([w, 0.0, 0.0], dtype=dtype)
      with backprop.GradientTape() as tape:
        tape.watch(hsv)
        loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv) * weights)
      grad = tape.gradient(loss, hsv)
      self.assertIsNotNone(grad)
      grad_val = self.evaluate(math_ops.cast(grad, dtypes.float64))
    expected_h = -1.5 * 2.0 ** (s_exp + v_exp + w_exp + 2)
    self.assertAllEqual(grad_val[0], expected_h)

  @parameterized.named_parameters(
      ('float16', dtypes.float16),
      ('bfloat16', dtypes.bfloat16),
  )
  def testGradHueNearZeroLowPrecision(self, dtype: dtypes.DType) -> None:
    with test_util.force_cpu():
      hsv = constant_op.constant(
          [[0.0, 1.0, 1.0], [2.0**-14, 1.0, 1.0]], dtype=dtype
      )
      weights = constant_op.constant(
          [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=dtype
      )
      with backprop.GradientTape() as tape:
        tape.watch(hsv)
        loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv) * weights)
      grad = tape.gradient(loss, hsv)
      self.assertIsNotNone(grad)
      grad_val = self.evaluate(math_ops.cast(grad, dtypes.float32))
    self.assertAllEqual(
        grad_val[..., 0], np.array([0.0, 6.0], dtype=np.float32)
    )

  @parameterized.named_parameters(
      ('rank2_empty', (0, 3)),
      ('rank4_empty', (2, 0, 4, 3)),
  )
  def testGradEmptyShapes(self, shape: tuple[int, ...]) -> None:
    empty_hsv = array_ops.zeros(shape, dtype=dtypes.float32)
    with backprop.GradientTape() as tape:
      tape.watch(empty_hsv)
      out = image_ops.hsv_to_rgb(empty_hsv)
    grad = tape.gradient(out, empty_hsv)
    self.assertIsNotNone(grad)
    grad_val = self.evaluate(grad)
    self.assertEqual(grad_val.shape, shape)
    self.assertEqual(grad_val.dtype, np.float32)

  @parameterized.named_parameters(
      ('dynamic_dims', (None, None, 3)),
      ('unknown_rank', None),
  )
  def testGradDynamicShapes(
      self, dynamic_shape: Sequence[int | None] | None
  ) -> None:
    sample = constant_op.constant(
        [[[0.25, 0.6, 0.8], [0.75, 0.4, 0.5]]], dtype=dtypes.float32
    )
    with backprop.GradientTape() as tape:
      tape.watch(sample)
      ref_loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(sample))
    ref_grad = tape.gradient(ref_loss, sample)
    expected = self.evaluate(ref_grad)

    spec = tensor_spec.TensorSpec(shape=dynamic_shape, dtype=dtypes.float32)

    @def_function.function(input_signature=[spec])
    def traced_grad(x):
      with backprop.GradientTape() as inner_tape:
        inner_tape.watch(x)
        loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(x))
      return inner_tape.gradient(loss, x)

    self.assertAllClose(self.evaluate(traced_grad(sample)), expected)

  def testGradIndexedSlicesUpstream(self) -> None:
    hsv = constant_op.constant(
        [[0.08, 0.7, 0.9], [0.25, 0.6, 0.8], [0.75, 0.4, 0.5]],
        dtype=dtypes.float64,
    )
    with backprop.GradientTape() as tape:
      tape.watch(hsv)
      gathered = array_ops.gather(image_ops.hsv_to_rgb(hsv), [0, 2])
      loss = math_ops.reduce_sum(gathered)
    grad = tape.gradient(loss, hsv)
    self.assertIsNotNone(grad)

    with backprop.GradientTape() as ref_tape:
      ref_tape.watch(hsv)
      mask = constant_op.constant([[1.0], [0.0], [1.0]], dtype=dtypes.float64)
      ref_loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv) * mask)
    expected = self.evaluate(ref_tape.gradient(ref_loss, hsv))
    self.assertAllClose(self.evaluate(grad), expected, atol=1e-12)

  def testGradJitCompileParity(self) -> None:
    hsv = constant_op.constant(
        [
            [0.0, 0.5, 0.8],
            [0.08, 0.7, 0.9],
            [0.25, 0.6, 0.8],
            [0.5, 0.4, 0.6],
            [0.75, 0.8, 0.5],
            [0.92, 0.3, 0.7],
        ],
        dtype=dtypes.float32,
    )
    weights = constant_op.constant(
        [
            [1.0, -0.5, 2.0],
            [0.3, 0.7, -1.2],
            [1.0, 1.0, 1.0],
            [-0.4, 1.5, 0.8],
            [0.6, -0.9, 0.2],
            [1.1, 0.2, -0.5],
        ],
        dtype=dtypes.float32,
    )

    def grad_fn(x, w):
      with backprop.GradientTape() as tape:
        tape.watch(x)
        loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(x) * w)
      return tape.gradient(loss, x)

    compiled = def_function.function(grad_fn, jit_compile=True)
    expected = self.evaluate(grad_fn(hsv, weights))
    actual = self.evaluate(compiled(hsv, weights))
    self.assertAllClose(actual, expected, rtol=1e-5, atol=1e-5)

  def testRoundTripRGBToHSVToRGBJacobian(self) -> None:
    rgb = constant_op.constant(
        [
            [0.8, 0.3, 0.2],
            [0.4, 0.9, 0.2],
            [0.2, 0.7, 0.5],
            [0.1, 0.4, 0.8],
            [0.6, 0.2, 0.9],
            [0.9, 0.2, 0.5],
        ],
        dtype=dtypes.float64,
    )

    def round_trip(x):
      return image_ops.hsv_to_rgb(image_ops.rgb_to_hsv(x))

    analytical, _ = gradient_checker_v2.compute_gradient(round_trip, [rgb])
    self.assertAllClose(analytical[0], np.eye(18, dtype=np.float64), atol=1e-10)

  def testSecondOrderGradient(self) -> None:
    # In sector 1 (1 < 6h < 2): R = v*(1 - s*(6h - 1)), G = v, B = v*(1 - s).
    hsv = constant_op.constant([0.25, 0.6, 0.8], dtype=dtypes.float64)
    weights = constant_op.constant([1.0, 2.0, 3.0], dtype=dtypes.float64)
    direction = constant_op.constant([0.5, -1.0, 0.25], dtype=dtypes.float64)
    with backprop.GradientTape() as outer_tape:
      outer_tape.watch(hsv)
      with backprop.GradientTape() as inner_tape:
        inner_tape.watch(hsv)
        loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv) * weights)
      first_grad = inner_tape.gradient(loss, hsv)
      projected = math_ops.reduce_sum(first_grad * direction)
    second_grad = outer_tape.gradient(projected, hsv)
    self.assertIsNotNone(second_grad)
    # Exact Hessian of L = w_r*v*(1 - s*(6h - 1)) + w_g*v + w_b*v*(1 - s):
    # d2L/dh2 = 0, d2L/dhds = -6*w_r*v, d2L/dhdv = -6*w_r*s,
    # d2L/ds2 = 0, d2L/dsdv = -w_r*(6h - 1) - w_b, d2L/dv2 = 0.
    w_r, _, w_b = 1.0, 2.0, 3.0
    h, s, v = 0.25, 0.6, 0.8
    hessian = np.array([
        [0.0, -6.0 * w_r * v, -6.0 * w_r * s],
        [-6.0 * w_r * v, 0.0, -w_r * (6.0 * h - 1.0) - w_b],
        [-6.0 * w_r * s, -w_r * (6.0 * h - 1.0) - w_b, 0.0],
    ])
    expected_hvp = hessian @ np.array([0.5, -1.0, 0.25])
    self.assertAllClose(self.evaluate(second_grad), expected_hvp, atol=1e-12)

  def testGradNonFiniteHues(self) -> None:
    hsv = constant_op.constant(
        [
            [np.nan, 0.5, 0.8],
            [np.inf, 0.5, 0.8],
            [-np.inf, 0.5, 0.8],
        ],
        dtype=dtypes.float64,
    )
    weights = constant_op.constant(
        [
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0],
            [-2.0, 0.5, 1.5],
        ],
        dtype=dtypes.float64,
    )
    with backprop.GradientTape() as tape:
      tape.watch(hsv)
      loss = math_ops.reduce_sum(image_ops.hsv_to_rgb(hsv) * weights)
    grad = tape.gradient(loss, hsv)
    self.assertIsNotNone(grad)
    grad_val = self.evaluate(grad)

    self.assertTrue(np.all(np.isnan(grad_val[0])))
    # For h = +/-inf, chroma clamps to [1, 0, 0], so dRGB/dh = 0,
    # dL/ds = -v * (w_g + w_b), and dL/dv = w_r + (1 - s) * (w_g + w_b).
    expected_inf = np.array(
        [
            [0.0, -0.8 * (2.0 + 3.0), 1.0 + 0.5 * (2.0 + 3.0)],
            [0.0, -0.8 * (0.5 + 1.5), -2.0 + 0.5 * (0.5 + 1.5)],
        ],
        dtype=np.float64,
    )
    self.assertAllClose(grad_val[1:], expected_inf, atol=1e-12)


class AdjustContrastOpTestBase(test.TestCase):
  """Tests the gradient of tf.image.adjust_contrast.

  The op is affine in the images and linear in the scalar factor, so
  gradient_checker_v2 validates both slots against the real forward kernel,
  which is what pins down the spatial reduction axes.
  """

  def testGradRank3(self):
    self._check_gradient([4, 5, 3])

  def testGradRank4(self):
    self._check_gradient([2, 4, 5, 3])

  def testGradRank5(self):
    self._check_gradient([2, 3, 4, 5, 3])

  def _check_gradient(self, shape):
    x = np.linspace(0.05, 0.95, num=int(np.prod(shape))).reshape(shape)
    x = x.astype(np.float32)
    factor = constant_op.constant(1.3, dtype=dtypes.float32)

    def f(image_tensor, factor_tensor):
      return image_ops.adjust_contrast(image_tensor, factor_tensor)

    with self.cached_session():
      analytical, numerical = gradient_checker_v2.compute_gradient(
          f, [constant_op.constant(x), factor]
      )
    max_error = gradient_checker_v2.max_error(analytical, numerical)
    self.assertLess(max_error, 1e-4)


_TRANSFORM_FILL_MODES = ['CONSTANT', 'NEAREST', 'REFLECT', 'WRAP']
_TRANSFORM_INTERPOLATIONS = ['NEAREST', 'BILINEAR']
_TRANSFORM_FILL_MODE_X_INTERPOLATION = [
    (fill_mode, interpolation)
    for fill_mode in _TRANSFORM_FILL_MODES
    for interpolation in _TRANSFORM_INTERPOLATIONS
]


@test_util.for_all_test_methods(
    test_util.disable_xla,
    'ImageProjectiveTransform forward XLA behaves divergently',
)
class ImageProjectiveTransformOpTestBase(test.TestCase, parameterized.TestCase):
  """Tests the gradient of ImageProjectiveTransformV2/V3.

  The forward op is linear in `images`, so for any `g` shaped like its
  output, `<forward(images), g> == <images, grad_fn(g)>` must hold exactly
  (up to float roundoff). That identity is what actually pins down that the
  registered gradient is a true adjoint of the resampling, rather than
  another resample through the inverted transform -- the latter silently
  duplicates or drops gradient mass wherever `fill_mode` clamps or folds an
  out-of-range coordinate, or the transform downscales, while still passing
  a looser numerical gradient check on inputs that don't hit those cases.
  """

  def _transform(
      self, images, transforms, output_shape, interpolation, fill_mode
  ):
    return gen_image_ops.image_projective_transform_v3(
        images=images,
        transforms=transforms,
        output_shape=output_shape,
        interpolation=interpolation,
        fill_mode=fill_mode,
        fill_value=0.0,
    )

  @parameterized.parameters(*_TRANSFORM_FILL_MODE_X_INTERPOLATION)
  def testAdjointIdentity(self, fill_mode, interpolation):
    rng = np.random.default_rng(0)
    batch, in_h, in_w, out_h, out_w, channels = 2, 5, 6, 4, 5, 2
    images_np = rng.standard_normal((batch, in_h, in_w, channels))
    grad_out_np = rng.standard_normal((batch, out_h, out_w, channels))
    # A representative non-trivial transform: rotation, translation, shear
    # and a touch of perspective, so every coefficient participates.
    transforms = constant_op.constant(
        [[0.9, -0.2, 1.0, 0.2, 0.9, -0.5, 0.002, -0.001]], dtype=dtypes.float32
    )

    with self.cached_session():
      images = constant_op.constant(images_np, dtype=dtypes.float64)
      grad_out = constant_op.constant(grad_out_np, dtype=dtypes.float64)
      with backprop.GradientTape() as tape:
        tape.watch(images)
        out = self._transform(
            images, transforms, [out_h, out_w], interpolation, fill_mode
        )
        lhs = math_ops.reduce_sum(out * grad_out)
      grad_images = tape.gradient(lhs, images)
      rhs = math_ops.reduce_sum(images * grad_images)
      self.assertAllClose(
          self.evaluate(lhs), self.evaluate(rhs), rtol=1e-6, atol=1e-6
      )

  @parameterized.parameters(*_TRANSFORM_FILL_MODE_X_INTERPOLATION)
  def testGradientChecker(self, fill_mode, interpolation):
    x = np.linspace(-1.0, 1.0, num=2 * 4 * 5 * 2).reshape([2, 4, 5, 2])
    x = x.astype(np.float64)
    transforms = constant_op.constant(
        [[1, 0.05, 0.5, -0.05, 1, -0.3, 0.001, -0.001]], dtype=dtypes.float32
    )

    def f(images):
      return self._transform(
          images, transforms, [4, 5], interpolation, fill_mode
      )

    with self.cached_session():
      err = gradient_checker_v2.max_error(
          *gradient_checker_v2.compute_gradient(f, [constant_op.constant(x)])
      )
    self.assertLess(err, 1e-4)

  def testNearestFillModeRegression(self):
    """github.com/tensorflow/tensorflow/issues/127241.

    With `interpolation="nearest"` and a fixed transform, the selected
    scalar output is linear in the image values by construction, so its
    gradient has a closed form this test checks directly rather than via
    finite differences: the transform maps output column 2 to input column
    3, out of range, clamped by `fill_mode="nearest"` back to column 2 --
    so `d(out[0,0,0])/dt = d(image[0,1,0])/dt` and
    `d(out[1,0,0])/dt = d(image[1,1,0])/dt`, giving 1*2 + 3*5 = 17. The
    previous (incorrect) gradient resampled through the inverted
    transform and, hitting the same clamp in reverse, double-counted
    column 0 to get 30 instead.
    """

    def target(t):
      image = array_ops.reshape(
          array_ops_stack.stack([(i + 1) * t - i for i in range(6)]),
          [1, 2, 3, 1],
      )
      transforms = constant_op.constant(
          [[1, 0, 1, 0, 1, 0, 0, 0]], dtype=dtypes.float32
      )
      y = self._transform(image, transforms, [2, 3], 'NEAREST', 'NEAREST')
      return y[0, 0, 0, 0] + 3 * y[0, 1, 0, 0]

    x = constant_op.constant(-50.0, dtype=dtypes.float64)
    with self.cached_session():
      with backprop.GradientTape() as tape:
        tape.watch(x)
        y = target(x)
      actual = tape.gradient(y, x)
      self.assertAllClose(self.evaluate(y), -863.0)
      self.assertAllClose(self.evaluate(actual), 17.0)

  @parameterized.parameters(*[
      (fill_mode, shape)
      for fill_mode in _TRANSFORM_FILL_MODES
      for shape in [(1, 1, 1, 1), (1, 1, 5, 1), (1, 5, 1, 1)]
  ])
  def testOnePixelWideInputIsFinite(self, fill_mode, shape):
    """Regression test for a `length == 1` axis dividing by zero.

    `_map_coordinate`'s WRAP and REFLECT branches divide by `length - 1`,
    which is 0 for a `length == 1` axis. The masked-out result is correct
    either way, but the *intermediate* division must not compute an inf/nan
    that then gets cast to int32, which is platform-dependent undefined
    behavior even when its result is later discarded.
    """
    images = constant_op.constant(
        np.random.default_rng(0).standard_normal(shape), dtype=dtypes.float32
    )
    transforms = constant_op.constant(
        [[1, 0, 0.3, 0, 1, 0.2, 0, 0]], dtype=dtypes.float32
    )

    with self.cached_session():
      with backprop.GradientTape() as tape:
        tape.watch(images)
        out = self._transform(
            images, transforms, [shape[1], shape[2]], 'BILINEAR', fill_mode
        )
        loss = math_ops.reduce_sum(out)
      grad = self.evaluate(tape.gradient(loss, images))
    self.assertTrue(np.all(np.isfinite(grad)))


if __name__ == '__main__':
  test.main()
