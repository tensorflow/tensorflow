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
"""Contains Gradient functions for image ops."""

from typing import Any

from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import array_ops_stack
from tensorflow.python.ops import gen_image_ops
from tensorflow.python.ops import math_ops


@ops.RegisterGradient("ResizeNearestNeighbor")
def _ResizeNearestNeighborGrad(op: ops.Operation, grad):
  """The derivatives for nearest neighbor resizing.

  Args:
    op: The ResizeNearestNeighbor op.
    grad: The tensor representing the gradient w.r.t. the output.

  Returns:
    The gradients w.r.t. the input and the output.
  """
  image = op.inputs[0]
  if image.get_shape()[1:3].is_fully_defined():
    image_shape = image.get_shape()[1:3]
  else:
    image_shape = array_ops.shape(image)[1:3]

  grads = gen_image_ops.resize_nearest_neighbor_grad(
      grad,
      image_shape,
      align_corners=op.get_attr("align_corners"),
      half_pixel_centers=op.get_attr("half_pixel_centers"))
  return [grads, None]


@ops.RegisterGradient("ResizeNearestNeighborGrad")
def _ResizeNearestNeighborGradGrad(op: ops.Operation, grad):
  """The transpose of the nearest neighbor resize gradient is a resize."""
  image = op.inputs[0]
  if image.get_shape()[1:3].is_fully_defined():
    image_shape = image.get_shape()[1:3]
  else:
    image_shape = array_ops.shape(image)[1:3]
  return [
      gen_image_ops.resize_nearest_neighbor(
          grad,
          image_shape,
          align_corners=op.get_attr("align_corners"),
          half_pixel_centers=op.get_attr("half_pixel_centers"),
      ),
      None,
  ]


@ops.RegisterGradient("AdjustContrastv2")
def _AdjustContrastGrad(op: ops.Operation, grad):
  """The derivatives for `tf.image.adjust_contrast`.

  The kernel computes `(images - mean) * contrast_factor + mean`, where
  `mean` is taken per batch and channel over the last three dimensions,
  which are interpreted as [height, width, channels].

  Args:
    op: The `AdjustContrastv2` `Operation`.
    grad: The tensor representing the gradient w.r.t. the output.

  Returns:
    The gradients w.r.t. the images and the contrast factor.
  """
  images = op.inputs[0]
  factor = op.inputs[1]
  factor_t = math_ops.cast(factor, images.dtype)
  static_rank = images.shape.rank
  if static_rank is not None:
    spatial_axes = list(range(static_rank - 3, static_rank - 1))
  else:
    dynamic_rank = array_ops.rank(images)
    spatial_axes = math_ops.range(dynamic_rank - 3, dynamic_rank - 1)
  mean = math_ops.reduce_mean(images, axis=spatial_axes, keepdims=True)
  grad_images = grad * factor_t + (1.0 - factor_t) * math_ops.reduce_mean(
      grad,
      axis=spatial_axes,
      keepdims=True,
  )
  grad_factor = math_ops.reduce_sum(
      math_ops.cast(grad, dtypes.float32)
      * (
          math_ops.cast(images, dtypes.float32)
          - math_ops.cast(mean, dtypes.float32)
      )
  )
  return grad_images, grad_factor


@ops.RegisterGradient("ResizeBilinear")
def _ResizeBilinearGrad(op: ops.Operation, grad):
  """The derivatives for bilinear resizing.

  Args:
    op: The ResizeBilinear op.
    grad: The tensor representing the gradient w.r.t. the output.

  Returns:
    The gradients w.r.t. the input.
  """
  image = op.inputs[0]
  grad0 = None
  if image.dtype.is_floating:
    grad0 = gen_image_ops.resize_bilinear_grad(
        grad,
        image,
        align_corners=op.get_attr("align_corners"),
        half_pixel_centers=op.get_attr("half_pixel_centers"),
    )
  return [grad0, None]


ops.NotDifferentiable("ResizeBilinearGrad")


@ops.RegisterGradient("ScaleAndTranslate")
def _ScaleAndTranslateGrad(op, grad):
  """The derivatives for ScaleAndTranslate transformation op.

  Args:
    op: The ScaleAndTranslate op.
    grad: The tensor representing the gradient w.r.t. the output.

  Returns:
    The gradients w.r.t. the input.
  """

  image = op.inputs[0]
  grad0 = None
  if image.dtype.is_floating:
    # ScaleAndTranslateGrad only has a float32 kernel and only reads the shape
    # of the original image, while the forward op also accepts half, bfloat16
    # and double images. Run it in float32 and return the input's dtype.
    grad0 = gen_image_ops.scale_and_translate_grad(
        grad,
        math_ops.cast(image, dtypes.float32),
        op.inputs[2],
        op.inputs[3],
        kernel_type=op.get_attr("kernel_type"),
        antialias=op.get_attr("antialias"),
    )
    grad0 = math_ops.cast(grad0, image.dtype)
  return [grad0, None, None, None]


@ops.RegisterGradient("ResizeBicubic")
def _ResizeBicubicGrad(op: ops.Operation, grad):
  """The derivatives for bicubic resizing.

  Args:
    op: The ResizeBicubic op.
    grad: The tensor representing the gradient w.r.t. the output.

  Returns:
    The gradients w.r.t. the input.
  """
  allowed_types = [dtypes.float32, dtypes.float64]
  image = op.inputs[0]
  grad0 = None
  if image.dtype.is_floating:
    # ResizeBicubicGrad only takes float32 and float64 images, so compute the
    # gradient for half and bfloat16 images in float32.
    if image.dtype not in allowed_types:
      image = math_ops.cast(image, dtypes.float32)
    grad0 = gen_image_ops.resize_bicubic_grad(
        grad,
        image,
        align_corners=op.get_attr("align_corners"),
        half_pixel_centers=op.get_attr("half_pixel_centers"),
    )
    grad0 = math_ops.cast(grad0, op.inputs[0].dtype)
  return [grad0, None]


@ops.RegisterGradient("CropAndResize")
def _CropAndResizeGrad(op: ops.Operation, grad):
  """The derivatives for crop_and_resize.

  We back-propagate to the image only when the input image tensor has floating
  point dtype but we always back-propagate to the input boxes tensor.

  Args:
    op: The CropAndResize op.
    grad: The tensor representing the gradient w.r.t. the output.

  Returns:
    The gradients w.r.t. the input image, boxes, as well as the always-None
    gradients w.r.t. box_ind and crop_size.
  """
  image = op.inputs[0]
  if image.get_shape().is_fully_defined():
    image_shape = image.get_shape().as_list()
  else:
    image_shape = array_ops.shape(image)

  allowed_types = [dtypes.float16, dtypes.float32, dtypes.float64]
  if op.inputs[0].dtype in allowed_types:
    # pylint: disable=protected-access
    grad0 = gen_image_ops.crop_and_resize_grad_image(
        grad, op.inputs[1], op.inputs[2], image_shape, T=op.get_attr("T"),
        method=op.get_attr("method"))
    # pylint: enable=protected-access
  else:
    grad0 = None

  # `grad0` is the gradient to the input image pixels and it
  # has been implemented for nearest neighbor and bilinear sampling
  # respectively. `grad1` is the gradient to the input crop boxes' coordinates.
  # When using nearest neighbor sampling, the gradient to crop boxes'
  # coordinates are not well defined. In practice, we still approximate
  # grad1 using the gradient derived from bilinear sampling.
  grad1 = gen_image_ops.crop_and_resize_grad_boxes(
      grad, op.inputs[0], op.inputs[1], op.inputs[2])

  return [grad0, grad1, None, None]


def _CustomReciprocal(x):
  """Wrapper function around `math_ops.div_no_nan()` to perform a "safe" reciprocal incase the input is zero. Avoids divide by zero and NaNs.

  Input:
    x -> input tensor to be reciprocat-ed.
  Returns:
    x_reciprocal -> reciprocal of x without NaNs.
  """
  return math_ops.div_no_nan(math_ops.cast(1.0, x.dtype), x)


@ops.RegisterGradient("RGBToHSV")
def _RGBToHSVGrad(op: ops.Operation, grad):
  """The gradients for `rgb_to_hsv` operation.

  This function is a piecewise continuous function as defined here:
  https://en.wikipedia.org/wiki/HSL_and_HSV#From_RGB
  We perform the multivariate derivative and compute all partial derivatives
  separately before adding them in the end. Formulas are given before each
  partial derivative calculation.

  Args:
    op: The `rgb_to_hsv` `Operation` that we are differentiating.
    grad: Gradient with respect to the output of the `rgb_to_hsv` op.

  Returns:
    Gradients with respect to the input of `rgb_to_hsv`.
  """
  # Input Channels
  reds = op.inputs[0][..., 0]
  greens = op.inputs[0][..., 1]
  blues = op.inputs[0][..., 2]
  # Output Channels
  saturation = op.outputs[0][..., 1]
  value = op.outputs[0][..., 2]

  dtype = op.inputs[0].dtype

  # Mask/Indicator for max and min values of each pixel.
  # Arbitrary assignment in case of tie breakers with R>G>B.
  # Max values
  red_biggest = math_ops.cast((reds >= blues) & \
                 (reds >= greens), dtype)
  green_biggest = math_ops.cast((greens > reds) & \
                   (greens >= blues), dtype)
  blue_biggest = math_ops.cast((blues > reds) & \
                  (blues > greens), dtype)
  # Min values
  red_smallest = math_ops.cast((reds < blues) & \
                  (reds < greens), dtype)
  green_smallest = math_ops.cast((greens <= reds) & \
                    (greens < blues), dtype)
  blue_smallest = math_ops.cast((blues <= reds) & \
                   (blues <= greens), dtype)

  # Derivatives of R, G, B wrt Value slice
  dv_dr = red_biggest
  dv_dg = green_biggest
  dv_db = blue_biggest

  # Derivatives of R, G, B wrt Saturation slice

  # The first term in the addition is the case when the corresponding color
  # from (r,g,b) was "MAX"
  # -> derivative = MIN/square(MAX), MIN could be one of the other two colors
  # The second term is the case when the corresponding color from
  # (r,g,b) was "MIN"
  # -> derivative = -1/MAX, MAX could be one of the other two colours.
  ds_dr = math_ops.cast(reds > 0, dtype) * math_ops.add(
      red_biggest * math_ops.add(green_smallest * greens, blue_smallest * blues)
      * _CustomReciprocal(math_ops.square(reds)), red_smallest * -1 *
      _CustomReciprocal((green_biggest * greens) + (blue_biggest * blues)))
  ds_dg = math_ops.cast(greens > 0, dtype) * math_ops.add(
      green_biggest * math_ops.add(red_smallest * reds, blue_smallest * blues) *
      _CustomReciprocal(math_ops.square(greens)), green_smallest * -1 *
      _CustomReciprocal((red_biggest * reds) + (blue_biggest * blues)))
  ds_db = math_ops.cast(blues > 0, dtype) * math_ops.add(
      blue_biggest * math_ops.add(green_smallest * greens, red_smallest * reds)
      * _CustomReciprocal(math_ops.square(blues)), blue_smallest * -1 *
      _CustomReciprocal((green_biggest * greens) + (red_biggest * reds)))

  # Derivatives of R, G, B wrt Hue slice

  # Need to go case by case for each color.
  # for red, dh_dr -> dh_dr_1 + dh_dr_2 + dh_dr_3 + dh_dr_4 + dh_dr_5
  # dh_dr_1 ->
  # if red was MAX, then derivative = 60 * -1 * (G-B)/square(MAX-MIN) == 60 *\
  #  -1 * (greens-blues) * reciprocal(square(saturation)) * \
  #  reciprocal(square(value))
  # elif green was MAX, there are two subcases
  # ie when red was MIN and when red was NOT MIN
  #   dh_dr_2 ->
  #   if red was MIN (use UV rule) ->  60 * ((1 * -1/(MAX-MIN)) +\
  #     (B-R)*(-1/square(MAX-MIN) * -1)) == 60 * (blues - greens) *\
  #     reciprocal(square(reds - greens))
  #   dh_dr_3 ->
  #   if red was NOT MIN -> 60 * -1/MAX-MIN == -60 * reciprocal(greens-blues)
  # elif blue was MAX, there are two subcases
  #   dh_dr_4 ->
  #   if red was MIN (similarly use the UV rule) -> 60 * (blues - greens) *\
  #     reciprocal(square(blues - reds))
  #   dh_dr_5 ->
  #   if red was NOT MIN -> 60 * 1/MAX-MIN == 60 * reciprocal(blues-greens)
  dh_dr_1 = 60 * (
      math_ops.cast(reds > 0, dtype) * red_biggest * -1 *
      (greens - blues) * _CustomReciprocal(math_ops.square(saturation)) *
      _CustomReciprocal(math_ops.square(value)))
  dh_dr_2 = 60 * (
      math_ops.cast(greens > 0, dtype) * green_biggest * red_smallest *
      (blues - greens) * _CustomReciprocal(math_ops.square(reds - greens)))
  dh_dr_3 = 60 * (
      math_ops.cast(greens > 0, dtype) * green_biggest * blue_smallest * -1 *
      _CustomReciprocal(greens - blues))
  dh_dr_4 = 60 * (
      math_ops.cast(blues > 0, dtype) * blue_biggest * red_smallest *
      (blues - greens) * _CustomReciprocal(math_ops.square(blues - reds)))
  dh_dr_5 = 60 * (
      math_ops.cast(blues > 0, dtype) * blue_biggest * green_smallest *
      _CustomReciprocal(blues - greens))

  dh_dr = dh_dr_1 + dh_dr_2 + dh_dr_3 + dh_dr_4 + dh_dr_5
  # Converting from degrees to [0,1] scale as specified in
  # https://www.tensorflow.org/api_docs/python/tf/image/rgb_to_hsv
  dh_dr = dh_dr / 360

  # for green, dh_dg -> dh_dg_1 + dh_dg_2 + dh_dg_3 + dh_dg_4 + dh_dg_5
  # dh_dg_1 ->
  # if green was MAX, then derivative = 60 * -1 * (B-R)/square(MAX-MIN) == 60 *\
  #   -1 * (blues - reds) * reciprocal(square(saturation)) * \
  #   reciprocal(square(value))
  # elif red was MAX, there are two subcases ie
  # when green was MIN and when green was NOT MIN
  #   dh_dg_2 ->
  #   if green was MIN (use UV rule) ->  60 * ((1 * 1/(MAX-MIN)) + \
  #     (greens-blues) * (-1/square(MAX-MIN) * -1)) == 60 * \
  #     ((reciprocal(reds-greens) + (greens-blues) * \
  #     reciprocal(square(reds-greens))))
  #   dh_dg_3 ->
  #   if green was NOT MIN -> 60 * 1/MAX-MIN == 60 * reciprocal(reds - blues)
  # elif blue was MAX, there are two subcases
  #   dh_dg_4 ->
  #   if green was MIN (similarly use the UV rule) -> 60 * -1 * \
  #     (reciprocal(blues - greens) + (reds-greens)* -1 * \
  #     reciprocal(square(blues-greens)))
  #   dh_dr_5 ->
  #   if green was NOT MIN -> 60 * -1/MAX-MIN == -60 * reciprocal(blues - reds)
  dh_dg_1 = 60 * (
      math_ops.cast(greens > 0, dtype) * green_biggest * -1 *
      (blues - reds) * _CustomReciprocal(math_ops.square(saturation)) *
      _CustomReciprocal(math_ops.square(value)))
  dh_dg_2 = 60 * (
      math_ops.cast(reds > 0, dtype) * red_biggest * green_smallest *
      (reds - blues) * _CustomReciprocal(math_ops.square(reds - greens)))
  dh_dg_3 = 60 * (
      math_ops.cast(reds > 0, dtype) * red_biggest * blue_smallest *
      _CustomReciprocal(reds - blues))
  dh_dg_4 = 60 * (
      math_ops.cast(blues > 0, dtype) * blue_biggest * green_smallest *
      (reds - blues) * _CustomReciprocal(math_ops.square(blues - greens)))
  dh_dg_5 = 60 * (
      math_ops.cast(blues > 0, dtype) * blue_biggest * red_smallest * -1 *
      _CustomReciprocal(blues - reds))

  dh_dg = dh_dg_1 + dh_dg_2 + dh_dg_3 + dh_dg_4 + dh_dg_5
  # Converting from degrees to [0,1] scale as specified in
  # https://www.tensorflow.org/api_docs/python/tf/image/rgb_to_hsv
  dh_dg = dh_dg / 360

  # for blue, dh_db -> dh_db_1 + dh_db_2 + dh_db_3 + dh_db_4 + dh_db_5
  # dh_db_1 ->
  # if blue was MAX, then derivative = 60 * -1 * (R-G)/square(MAX-MIN) == 60 *\
  #   -1 * reciprocal(square(saturation)) * reciprocal(square(value))
  # elif red was MAX, there are two subcases
  # ie when blue was MIN and when blue was NOT MIN
  #   dh_dg_2 ->
  #   if blue was MIN (use UV rule) ->  60 * ((1 * -1/(MAX-MIN)) + \
  #     (greens-blues) * (-1/square(MAX-MIN) * -1)) == 60 * (greens - reds) *\
  #     reciprocal(square(reds - blues))
  #   dh_dg_3 ->
  #   if blue was NOT MIN -> 60 * -1/MAX-MIN == 60 * -1 * \
  #     reciprocal(reds - greens)
  # elif green was MAX, there are two subcases
  #   dh_dg_4 ->
  #   if blue was MIN (similarly use the UV rule) -> 60 * -1 * \
  #     (reciprocal(greens - blues) + (blues - reds) * -1 * \
  #     reciprocal(square(greens - blues)))
  #   dh_dr_5 ->
  #   if blue was NOT MIN -> 60 * 1/MAX-MIN == 60 * reciprocal(greens - reds)
  dh_db_1 = 60 * (
      math_ops.cast(blues > 0, dtype) * blue_biggest * -1 *
      (reds - greens) * _CustomReciprocal(math_ops.square(saturation)) *
      _CustomReciprocal(math_ops.square(value)))
  dh_db_2 = 60 * (
      math_ops.cast(reds > 0, dtype) * red_biggest * blue_smallest *
      (greens - reds) * _CustomReciprocal(math_ops.square(reds - blues)))
  dh_db_3 = 60 * (
      math_ops.cast(reds > 0, dtype) * red_biggest * green_smallest * -1 *
      _CustomReciprocal(reds - greens))
  dh_db_4 = 60 * (
      math_ops.cast(greens > 0, dtype) * green_biggest * blue_smallest *
      (greens - reds) * _CustomReciprocal(math_ops.square(greens - blues)))
  dh_db_5 = 60 * (
      math_ops.cast(greens > 0, dtype) * green_biggest * red_smallest *
      _CustomReciprocal(greens - reds))

  dh_db = dh_db_1 + dh_db_2 + dh_db_3 + dh_db_4 + dh_db_5
  # Converting from degrees to [0,1] scale as specified in
  # https://www.tensorflow.org/api_docs/python/tf/image/rgb_to_hsv
  dh_db = dh_db / 360

  # Gradients wrt to inputs
  dv_drgb = array_ops_stack.stack(
      [grad[..., 2] * dv_dr, grad[..., 2] * dv_dg, grad[..., 2] * dv_db],
      axis=-1)
  ds_drgb = array_ops_stack.stack(
      [grad[..., 1] * ds_dr, grad[..., 1] * ds_dg, grad[..., 1] * ds_db],
      axis=-1)
  dh_drgb = array_ops_stack.stack(
      [grad[..., 0] * dh_dr, grad[..., 0] * dh_dg, grad[..., 0] * dh_db],
      axis=-1)

  gradient_input = math_ops.add(math_ops.add(dv_drgb, ds_drgb), dh_drgb)
  return gradient_input


def _GatherOrderedRgb(
    masks: tuple[Any, Any, Any, Any, Any, Any],
    channels: tuple[Any, Any, Any],
) -> tuple[Any, Any, Any]:
  """Gathers `(max, mid, min)` channel slices using `masks`."""
  max_r, max_g, _, min_r, min_g, _ = masks
  tr, tg, tb = channels
  t_max = array_ops.where_v2(max_r, tr, array_ops.where_v2(max_g, tg, tb))
  t_min = array_ops.where_v2(min_r, tr, array_ops.where_v2(min_g, tg, tb))
  t_mid = array_ops.where_v2(
      max_r | min_r, array_ops.where_v2(max_g | min_g, tb, tg), tr
  )
  return t_max, t_mid, t_min


def _OrderRgbChannels(
    images: Any,
) -> tuple[tuple[Any, Any, Any, Any, Any, Any], Any, Any, Any]:
  """Partitions RGB channels into disjoint `(max, mid, min)` masks and values.

  Ties are broken deterministically with `R > G > B` for max and `B < G < R`
  for min so the assignment is always a permutation of the three channels.

  Args:
    images: Float32 tensor with last dimension 3.

  Returns:
    A tuple `(masks, v_max, v_mid, v_min)` where `masks` is
    `(max_r, max_g, max_b, min_r, min_g, min_b)`.
  """
  r = images[..., 0]
  g = images[..., 1]
  b = images[..., 2]
  max_r = (r >= g) & (r >= b)
  max_g = (~max_r) & (g >= b)
  max_b = (~max_r) & (~max_g)
  min_b = (b <= r) & (b <= g)
  min_g = (~min_b) & (g <= r)
  min_r = (~min_b) & (~min_g)
  masks = (max_r, max_g, max_b, min_r, min_g, min_b)
  v_max, v_mid, v_min = _GatherOrderedRgb(masks, (r, g, b))
  return masks, v_max, v_mid, v_min


def _ScatterOrderedRgb(
    masks: tuple[Any, Any, Any, Any, Any, Any],
    w_max: Any,
    w_mid: Any,
    w_min: Any,
) -> Any:
  """Scatters `(max, mid, min)` channel gradients back into `(R, G, B)`."""
  max_r, max_g, max_b, min_r, min_g, min_b = masks
  gr = array_ops.where_v2(max_r, w_max, array_ops.where_v2(min_r, w_min, w_mid))
  gg = array_ops.where_v2(max_g, w_max, array_ops.where_v2(min_g, w_min, w_mid))
  gb = array_ops.where_v2(max_b, w_max, array_ops.where_v2(min_b, w_min, w_mid))
  return array_ops_stack.stack([gr, gg, gb], axis=-1)


@ops.RegisterGradient("AdjustHue")
def _AdjustHueGrad(op: ops.Operation, grad: Any) -> tuple[Any, Any]:
  """The derivatives for `tf.image.adjust_hue`.

  Inside each input and output hue sector, the op keeps `v_max` and `v_min`
  unchanged (permuted to the output sector) and sets the middle output channel
  to `alpha * v_max + sigma * v_mid + (1 - alpha - sigma) * v_min`, where
  `sigma` is +1 when input and output sectors have the same parity and -1
  otherwise, `sigma_out` is +1 for even output sectors and -1 for odd, and
  `alpha = 0.5 * (1 - sigma) + sigma_out * (d_frac - carry)` from the centered
  fractional shift `d_frac` of `6 * delta` in `[-0.5, 0.5]` and signed sector
  carry `carry` in `{-1, 0, 1}`. Evaluating this directly keeps backward
  weights bounded without dividing by chroma or value.

  This follows the CPU kernel when `v_max <= 0` and still rotates hue; the GPU
  and XLA forward kernels instead zero saturation and output
  `(v_max, v_max, v_max)` for non-positive-value pixels.

  Args:
    op: The `AdjustHue` `Operation`.
    grad: Gradient with respect to the output of `AdjustHue`.

  Returns:
    Gradients with respect to `images` and `delta`.
  """
  images = op.inputs[0]
  delta = op.inputs[1]
  images_f32 = math_ops.cast(images, dtypes.float32)
  grad_f32 = ops.convert_to_tensor(math_ops.cast(grad, dtypes.float32))

  masks, v_max, v_mid, v_min = _OrderRgbChannels(images_f32)
  max_r, max_g, max_b, min_r, min_g, min_b = masks
  chroma = v_max - v_min
  in_even = (max_r & min_b) | (max_g & min_r) | (max_b & min_g)
  c_in = array_ops.where_v2(
      max_r,
      array_ops.where_v2(min_b, 0.0, 5.0),
      array_ops.where_v2(
          max_g,
          array_ops.where_v2(min_b, 1.0, 2.0),
          array_ops.where_v2(min_r, 3.0, 4.0),
      ),
  )

  scaled_delta = 6.0 * delta
  d_floor = math_ops.floor(scaled_delta)
  d_int = d_floor + array_ops.where_v2(scaled_delta - d_floor > 0.5, 1.0, 0.0)
  d_frac = scaled_delta - d_int
  backwards = d_frac < 0.0
  dist_to_edge = array_ops.where_v2(
      math_ops.equal(in_even, backwards), v_mid - v_min, v_max - v_mid
  )
  step = d_frac * chroma
  carry = (chroma > 0.0) & array_ops.where_v2(
      backwards,
      -step > dist_to_edge,
      (d_frac > 0.0) & (step >= dist_to_edge),
  )
  carry_f = math_ops.cast(carry, dtypes.float32) * array_ops.where_v2(
      backwards, -1.0, 1.0
  )
  c_out_raw = c_in + math_ops.floormod(d_int, 6.0) + carry_f
  c_out = array_ops.where_v2(
      c_out_raw < 0.0,
      c_out_raw + 6.0,
      array_ops.where_v2(c_out_raw >= 6.0, c_out_raw - 6.0, c_out_raw),
  )

  s0 = math_ops.equal(c_out, 0.0)
  s1 = math_ops.equal(c_out, 1.0)
  s2 = math_ops.equal(c_out, 2.0)
  s3 = math_ops.equal(c_out, 3.0)
  s4 = math_ops.equal(c_out, 4.0)
  s5 = math_ops.equal(c_out, 5.0)

  gr = grad_f32[..., 0]
  gg = grad_f32[..., 1]
  gb = grad_f32[..., 2]
  g_max_out = array_ops.where_v2(
      s0 | s5, gr, array_ops.where_v2(s1 | s2, gg, gb)
  )
  g_min_out = array_ops.where_v2(
      s2 | s3, gr, array_ops.where_v2(s4 | s5, gg, gb)
  )
  g_mid_out = array_ops.where_v2(
      s1 | s4, gr, array_ops.where_v2(s0 | s3, gg, gb)
  )

  out_even = s0 | s2 | s4
  sigma_out = array_ops.where_v2(out_even, 1.0, -1.0)
  sigma = array_ops.where_v2(math_ops.equal(in_even, out_even), 1.0, -1.0)
  base = 0.5 * (1.0 - sigma)
  offset = sigma_out * carry_f
  residual = sigma_out * d_frac
  alpha = (base - offset) + residual
  beta = (base + offset) - residual

  # Split coeff > 1 to avoid intermediate float32 overflow on large grad.
  alpha_gt1 = alpha > 1.0
  w_max = (
      g_max_out + array_ops.where_v2(alpha_gt1, g_mid_out, 0.0)
  ) + array_ops.where_v2(alpha_gt1, alpha - 1.0, alpha) * g_mid_out
  w_mid = sigma * g_mid_out
  beta_gt1 = beta > 1.0
  w_min = (
      g_min_out + array_ops.where_v2(beta_gt1, g_mid_out, 0.0)
  ) + array_ops.where_v2(beta_gt1, beta - 1.0, beta) * g_mid_out
  grad_images = _ScatterOrderedRgb(masks, w_max, w_mid, w_min)
  grad_delta = 6.0 * math_ops.reduce_sum(g_mid_out * sigma_out * chroma)
  grad_delta = array_ops.where_v2(math_ops.is_nan(delta), delta, grad_delta)
  return math_ops.cast(grad_images, images.dtype), grad_delta


@ops.RegisterGradient("AdjustSaturation")
def _AdjustSaturationGrad(op: ops.Operation, grad: Any) -> tuple[Any, Any]:
  """The derivatives for `tf.image.adjust_saturation`.

  In ordered channel form `(v_max, v_mid, v_min)` with `chroma = v_max - v_min`,
  the forward op simplifies to:
  - `(v_max, v_max, v_max)` when `v_max <= 0` or `scale <= 0`;
  - `scale * x + (1 - scale) * v_max` when `v_max > 0`, `scale > 0`, and
    `scale * chroma <= v_max` (including positive gray pixels, where
    `grad_scale` is 0);
  - `(v_max, v_max * (v_mid - v_min) / chroma, 0)` when `v_max > 0`,
    `chroma > 0`, and `scale * chroma > v_max`.

  Clamp endpoints use the zero subgradient for `scale`.

  Args:
    op: The `AdjustSaturation` `Operation`.
    grad: Gradient with respect to the output of `AdjustSaturation`.

  Returns:
    Gradients with respect to `images` and `scale`.
  """
  images = op.inputs[0]
  scale = op.inputs[1]
  images_f32 = math_ops.cast(images, dtypes.float32)
  grad_f32 = ops.convert_to_tensor(math_ops.cast(grad, dtypes.float32))

  masks, v_max, v_mid, v_min = _OrderRgbChannels(images_f32)
  g_max, g_mid, g_min = _GatherOrderedRgb(
      masks, (grad_f32[..., 0], grad_f32[..., 1], grad_f32[..., 2])
  )
  chroma = v_max - v_min
  value_positive = v_max > 0.0
  colored = value_positive & (chroma > 0.0)
  c_colored = array_ops.where_v2(colored, chroma, 1.0)
  limit = v_max / c_colored
  clamped_high = colored & (scale > limit)
  in_range = value_positive & (scale > 0.0) & ~clamped_high
  scale_live = in_range & colored & (scale < limit)

  active_scale = array_ops.where_v2(in_range, scale, 0.0)
  mix = array_ops.where_v2(clamped_high, 0.0, 1.0 - active_scale)
  mid_term = mix * g_mid
  min_term = mix * g_min
  # Pair canceling terms first to avoid intermediate float32 overflow.
  cancel = math_ops.not_equal(mid_term < 0.0, min_term < 0.0)
  first = array_ops.where_v2(cancel, min_term, g_max)
  last = array_ops.where_v2(cancel, g_max, min_term)
  w_max_in = (first + mid_term) + last
  w_mid_in = active_scale * g_mid
  w_min_in = active_scale * g_min

  u_mid = (v_mid - v_min) / c_colored
  v_over_c = array_ops.where_v2(clamped_high, limit, 0.0)
  m_over_c = array_ops.where_v2(clamped_high, v_min / c_colored, 0.0)
  w_max_high = g_max - g_mid * (m_over_c * u_mid)
  w_mid_high = g_mid * v_over_c
  mid_diff = v_max - v_mid
  mid_gap_ratio = mid_diff / c_colored
  w_min_high = -g_mid * (v_over_c * mid_gap_ratio)

  w_max = array_ops.where_v2(clamped_high, w_max_high, w_max_in)
  w_mid = array_ops.where_v2(
      in_range, w_mid_in, array_ops.where_v2(clamped_high, w_mid_high, 0.0)
  )
  w_min = array_ops.where_v2(
      in_range, w_min_in, array_ops.where_v2(clamped_high, w_min_high, 0.0)
  )
  grad_images = _ScatterOrderedRgb(masks, w_max, w_mid, w_min)
  g_mid_s = array_ops.where_v2(scale_live, g_mid, 0.0)
  g_min_s = array_ops.where_v2(scale_live, g_min, 0.0)
  # Factor out chroma when products risk intermediate float32 overflow.
  safe_max = 0.25 * float(dtypes.float32.max)
  mid_large = math_ops.maximum(mid_diff, 1.0)
  c_large = math_ops.maximum(c_colored, 1.0)
  mid_risk = (mid_diff > 1.0) & (math_ops.abs(g_mid_s) > safe_max / mid_large)
  min_risk = math_ops.abs(g_min_s) > safe_max / c_large
  large = colored & (chroma > 1.0) & (mid_risk | min_risk)
  factor = array_ops.where_v2(large, chroma, 1.0)
  mid_gap = array_ops.where_v2(large, mid_gap_ratio, mid_diff)
  min_gap = array_ops.where_v2(large, 1.0, chroma)
  grad_scale = -math_ops.reduce_sum(
      (g_mid_s * mid_gap + g_min_s * min_gap) * factor
  )
  return math_ops.cast(grad_images, images.dtype), grad_scale
